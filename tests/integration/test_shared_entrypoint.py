"""CPU integration tests for upstream slime/Ray shared-Megatron entrypoints.

Covers top-level callable loading, cross-process Ray named registry binding with strong
reference retention until unbind, unconditional evidence cross-verification, fail-closed
mode validation, multi-rank deadlock-free preflight/update coordination, and seed safety.
Real GPU/Ray/NCCL execution is verified separately.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import importlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from slime_kl0.backends.megatron import CollectiveSyncError, load_megatron_kl0
from slime_kl0.integrations.slime import entrypoint
from slime_kl0.integrations.slime.entrypoint import (
    DEFAULT_ACTOR_REGISTRY_NAMESPACE,
    SHARED_POSTPROCESS_HOOK_PATH,
    SHARED_ROLLOUT_FUNCTION_PATH,
    _resolve_eos_token_ids,
    bind_shared_actors,
    create_shared_training_models,
    generate_shared_rollout,
    resolve_shared_actors,
    shared_rollout_postprocess,
    unbind_shared_actors,
    validate_shared_ray_args,
)
from slime_kl0.integrations.slime.shared_actor import (
    _fixed_rank_seed,
    _make_rollout_fn_output,
    _resolve_actor_rank_world,
    audit_shared_rollout_data,
    build_runtime_context_from_actor,
    create_shared_megatron_actor_cls,
)
from slime_kl0.integrations.slime.sync import (
    plan_continuous_ep_shards,
    plan_fixed_ep_shards,
)

from ._module_stubs import stub_modules
from ._fake_megatron_kl0 import (
    FakeKL0Config,
    default_generate,
    default_generate_continuous,
    make_fake_megatron_kl0,
)


def _serializable_test_reward_fn(_args, sample) -> float:
    return float(sample.response_length * 2 + sample.index)


class _Vec(list):
    def tolist(self):
        return list(self)


class _FakeModel:
    def __init__(self) -> None:
        self.training = True
        self.weight_step = 0
        self.config = SimpleNamespace(num_layers=2)

    def train(self, mode: bool = True) -> "_FakeModel":
        self.training = bool(mode)
        return self

    def eval(self) -> "_FakeModel":
        self.training = False
        return self

    def logprobs_for(self, prompt: Sequence[int], response: Sequence[int]) -> list[float]:
        base = -0.25 * (self.weight_step + 1)
        return [base - 0.0625 * ((tok + idx + len(prompt)) % 7) for idx, tok in enumerate(response)]


class _FakeInstallReport(dict):
    def __enter__(self) -> "_FakeInstallReport":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        pass

    def uninstall(self) -> int:
        return 1


class _FakeSample:
    class Status:
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    def __init__(self, *, index: int, prompt: Sequence[int] | str, max_new_tokens: int | None = None) -> None:
        self.index = index
        self.prompt = list(prompt) if isinstance(prompt, (list, tuple)) else prompt
        self.tokens: list[int] = list(prompt) if isinstance(prompt, (list, tuple)) else []
        self.response = ""
        self.response_length = 0
        self.rollout_log_probs: list[float] | None = None
        self.weight_versions: list[str] = []
        self.loss_mask: list[int] | None = None
        self.status = self.Status.PENDING
        self.rollout_id: int | None = None
        self.reward: float | None = None
        self.max_new_tokens = max_new_tokens
        self.metadata: dict = {}


class _GroupedDataSource:
    def __init__(self, rounds: Sequence[list[list[_FakeSample]]]) -> None:
        self._rounds = list(rounds)
        self._cursor = 0

    def get_samples(self, batch_size: int) -> list[list[_FakeSample]]:
        out = self._rounds[self._cursor]
        self._cursor += 1
        return out[:batch_size]


class _FakeActorBase:
    def __init__(self, rank: int, world_size: int, collective_min_max=None) -> None:
        self.rank = rank
        self.local_rank = rank
        self.world_size = world_size
        self._kl0_collective_min_max = collective_min_max
        self.args = None
        self.role = None
        self.model = None
        self.optimizer = None
        self.opt_param_scheduler = None
        self.rollout_data_postprocess = None

    def init(self, args, role: str, with_ref: bool = False, with_opd_teacher: bool = False) -> int:
        self.args = args
        self.role = role
        self.model = [_FakeModel()]
        self.optimizer = SimpleNamespace(step=lambda: None)
        self.opt_param_scheduler = SimpleNamespace()
        return getattr(args, "start_rollout_id", 0) or 0

    def train_actor(self, rollout_id: int, rollout_data: dict, external_data=None) -> None:
        model = self.model[0]
        computed = []
        for toks, resp_len in zip(rollout_data["tokens"], rollout_data["response_lengths"], strict=True):
            computed.append(model.logprobs_for(toks[:-resp_len], toks[-resp_len:]))
        rollout_data["log_probs"] = computed
        if self.rollout_data_postprocess is not None:
            self.rollout_data_postprocess(self.args, rollout_id, rollout_data)
        model.weight_step += 1

    def update_weights(self):
        return "external"


class _FakeRayRef:
    def __init__(self, value) -> None:
        self.value = value


class _FakeRayMethod:
    def __init__(self, fn) -> None:
        self._fn = fn

    def remote(self, *args, **kwargs) -> _FakeRayRef:
        return _FakeRayRef(self._fn(*args, **kwargs))


class _FakeRayActorHandle:
    """Mimics a Ray ActorHandle exposing `.method.remote(...)`."""

    def __init__(self, impl) -> None:
        self._impl = impl
        self.killed = False

    def __getattr__(self, name: str):
        attr = getattr(self._impl, name)
        if callable(attr):
            return _FakeRayMethod(attr)
        return attr


class _FakeRayModule(types.ModuleType):
    """Minimal in-memory Ray stand-in for cross-process named actor registry tests."""

    def __init__(self) -> None:
        super().__init__("ray")
        self.named_actors: dict[tuple[str, str], _FakeRayActorHandle] = {}
        self.killed_handles: list[_FakeRayActorHandle] = []

    def remote(self, *d_args, **d_kwargs):
        def _wrap(cls):
            class _RemoteClass:
                def options(self_opt, *, name: str, namespace: str, **_opts):
                    def _remote(*init_args, **init_kwargs):
                        handle = _FakeRayActorHandle(cls(*init_args, **init_kwargs))
                        self.named_actors[(namespace, name)] = handle
                        return handle

                    return SimpleNamespace(remote=_remote)

            return _RemoteClass()

        if len(d_args) == 1 and callable(d_args[0]) and not d_kwargs:
            return _wrap(d_args[0])
        return _wrap

    def get_actor(self, name: str, *, namespace: str):
        key = (namespace, name)
        if key not in self.named_actors:
            raise ValueError(f"Failed to look up actor with name {name!r} in namespace {namespace!r}")
        return self.named_actors[key]

    def get(self, refs):
        if isinstance(refs, list):
            return [r.value for r in refs]
        return refs.value

    def kill(self, handle, *, no_restart: bool = True):
        handle.killed = True
        self.killed_handles.append(handle)
        for key, stored in list(self.named_actors.items()):
            if stored is handle:
                del self.named_actors[key]


class _ThreadedBarrierCollective:
    """True multi-rank barrier reducer proving zero single-rank collective deadlocks."""

    def __init__(self, world_size: int, timeout: float = 3.0) -> None:
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=timeout)
        self.lock = threading.Lock()
        self.vectors: dict[int, list[int]] = {}
        self.calls = 0

    def reducer_for_rank(self, rank: int):
        def _reduce(vec: Sequence[int]) -> tuple[list[int], list[int]]:
            with self.lock:
                self.vectors[rank] = list(vec)
            self.barrier.wait()
            with self.lock:
                snapshot = [self.vectors[r] for r in range(self.world_size)]
            self.barrier.wait()
            if rank == 0:
                with self.lock:
                    self.calls += 1
            mins = [min(col) for col in zip(*snapshot, strict=True)]
            maxs = [max(col) for col in zip(*snapshot, strict=True)]
            return mins, maxs

        return _reduce


def _valid_args(tmp_dir: Path, **overrides) -> SimpleNamespace:
    base = dict(
        offload_train=False,
        offload_rollout=False,
        release_train=False,
        eval_interval=None,
        use_critic=False,
        use_fault_tolerance=False,
        fully_async=False,
        rollout_mode="sync",
        debug_rollout_only=False,
        debug_train_only=False,
        rollout_external=False,
        rollout_num_gpus=0,
        rollout_data_transport="object-store",
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        rollout_temperature=1,
        get_mismatch_metrics=True,
        kl0_enable_train_audit=True,
        kl0_backend="megatron",
        kl0_policy="strict",
        kl0_trace_dir=str(tmp_dir / "traces"),
        kl0_run_dir=str(tmp_dir / "run"),
        kl0_config=FakeKL0Config(),
        kl0_actor_registry_name="job-shared-0",
        rollout_function_path=SHARED_ROLLOUT_FUNCTION_PATH,
        rollout_batch_size=2,
        rollout_max_response_len=3,
        start_rollout_id=0,
        update_weight_start_version=0,
        seed=17,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _fake_run_rollout(ctx, cfg, backend, prompts, resp_len, seed):
    model = ctx.model
    seqs = []
    lps = []
    for idx, prompt in enumerate(prompts):
        resp = [100 + model.weight_step * 10 + ((seed + idx + step) % 5) for step in range(resp_len)]
        seqs.append(_Vec([*prompt, *resp]))
        lps.append(_Vec(model.logprobs_for(prompt, resp)))
    return SimpleNamespace(seqs=seqs, sampler_logprobs=lps)


def _split_by_dp_no_metadata(grouped_samples: Sequence[Sequence[_FakeSample]], rank: int, world_size: int) -> dict:
    """Mimics upstream d07f0eb1 BatchBuilder.split_by_dp: passes sample_indices, NO metadata/weight_versions."""
    flat = [s for group in grouped_samples for s in group]
    local = [s for i, s in enumerate(flat) if i % world_size == rank]
    return {
        "sample_indices": [s.index for s in local],
        "tokens": [list(s.tokens) for s in local],
        "response_lengths": [s.response_length for s in local],
        "rollout_log_probs": [list(s.rollout_log_probs) for s in local],
        "loss_masks": [list(s.loss_mask) for s in local],
    }


def _load_function(path: str):
    mod_name, attr_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod_name), attr_name)


class TestSharedEntrypointAndEvidence(unittest.TestCase):
    def tearDown(self) -> None:
        entrypoint._LOCAL_ACTOR_REGISTRIES.clear()
        entrypoint._RAY_REGISTRY_HANDLES.clear()
        entrypoint._RESOLVED_RAY_ACTORS.clear()
        entrypoint._TOKENIZER_CACHE.clear()

    def test_top_level_callables_load_and_fail_closed_when_unbound(self):
        self.assertIs(_load_function(SHARED_ROLLOUT_FUNCTION_PATH), generate_shared_rollout)
        self.assertIs(_load_function(SHARED_POSTPROCESS_HOOK_PATH), shared_rollout_postprocess)

        with TemporaryDirectory() as tmp:
            args = _valid_args(Path(tmp), kl0_actor_registry_name=None)
            with self.assertRaisesRegex(RuntimeError, "not bound"):
                generate_shared_rollout(args, 0, _GroupedDataSource([]))

            # Unbound Ray lookup fails closed (and does not swallow lookup errors).
            fake_ray = _FakeRayModule()
            args_named = _valid_args(Path(tmp), kl0_actor_registry_name="missing-reg")
            with stub_modules({"ray": fake_ray}):
                with self.assertRaisesRegex(ValueError, "Failed to look up actor"):
                    generate_shared_rollout(args_named, 0, _GroupedDataSource([]))

            with self.assertRaisesRegex(ValueError, "kl0_current_weight_version"):
                shared_rollout_postprocess(SimpleNamespace(rank=0), 0, {})

    def test_validate_shared_ray_args_rejects_all_unsupported_modes(self):
        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            validate_shared_ray_args(_valid_args(tdir), require_rollout_function_path=True)

            not_impl_cases = [
                {"offload_train": True},
                {"offload_rollout": True},
                {"release_train": True},
                {"eval_interval": 1},
                {"use_critic": True},
                {"use_fault_tolerance": True},
                {"fully_async": True},
                {"rollout_mode": "async"},
                {"rollout_data_transport": "straw"},
            ]
            for kw in not_impl_cases:
                with self.subTest(not_impl=kw):
                    with self.assertRaises(NotImplementedError):
                        validate_shared_ray_args(_valid_args(tdir, **kw))

            value_err_cases = [
                {"debug_rollout_only": True},
                {"debug_train_only": True},
                {"rollout_external": True},
                {"rollout_num_gpus": 4},
                {"tensor_model_parallel_size": 2},
                {"pipeline_model_parallel_size": 2},
                {"context_parallel_size": 2},
                {"rollout_temperature": 0.8},
                {"rollout_top_p": 0.8},
                {"rollout_top_k": 4},
                {"update_weight_transport": "disk"},
                {"get_mismatch_metrics": False},
                {"kl0_trace_dir": None},
                {"kl0_trace_dir": "   "},
                {"kl0_tokenizer_path": "   "},
                {"kl0_reward_fn_path": "   "},
                {"kl0_tokenizer": object(), "kl0_tokenizer_path": "/tok"},
                {"kl0_reward_fn": lambda a, s: 1.0, "kl0_reward_fn_path": "pkg.fn"},
            ]
            for kw in value_err_cases:
                with self.subTest(value_err=kw):
                    with self.assertRaises(ValueError):
                        validate_shared_ray_args(_valid_args(tdir, **kw))

            with self.assertRaises(ValueError):
                validate_shared_ray_args(
                    _valid_args(tdir, rollout_function_path="slime.rollout.sglang_rollout.generate_rollout"),
                    require_rollout_function_path=True,
                )

            with self.assertRaises(NotImplementedError):
                generate_shared_rollout(_valid_args(tdir), 0, _GroupedDataSource([]), evaluation=True)

    def test_ray_registry_strong_ref_and_two_round_upstream_loop_with_evidence(self):
        fake_ray = _FakeRayModule()
        fake_megatron, _tracker = make_fake_megatron_kl0()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_megatron}):
            tdir = Path(tmp)
            # Configure registry name on args BEFORE RolloutManager deepcopies args.
            args = _valid_args(
                tdir,
                kl0_actor_registry_name="job-ray-ep2",
                kl0_actor_registry_namespace="slime_kl0_test",
            )
            rollout_manager_args = copy.deepcopy(args)

            # Reject missing registry_name on args or mismatched explicit overrides.
            with self.assertRaisesRegex(ValueError, "before create_rollout_manager"):
                create_shared_training_models(
                    _valid_args(tdir, kl0_actor_registry_name=None),
                    pgs=None,
                    rollout_manager=SimpleNamespace(),
                    create_training_models_fn=lambda *a, **kw: (None, None),
                )
            with self.assertRaisesRegex(ValueError, "does not match args.kl0_actor_registry_name"):
                create_shared_training_models(
                    args,
                    pgs=None,
                    rollout_manager=SimpleNamespace(),
                    registry_name="different-name",
                    create_training_models_fn=lambda *a, **kw: (None, None),
                )
            with self.assertRaisesRegex(ValueError, "does not match args.kl0_actor_registry_namespace"):
                create_shared_training_models(
                    args,
                    pgs=None,
                    rollout_manager=SimpleNamespace(),
                    namespace="other-ns",
                    create_training_models_fn=lambda *a, **kw: (None, None),
                )

            raw_actors: list = []

            def _fake_create_training_models(m_args, _pgs, _rm, *, actor_cls):
                handles = []
                for rank in range(2):
                    actor = actor_cls(rank=rank, world_size=2)
                    actor.init(m_args, role="actor")
                    raw_actors.append(actor)
                    handles.append(_FakeRayActorHandle(actor))
                return SimpleNamespace(_actor_handlers=handles), None

            with stub_modules({"ray": fake_ray}):
                actor_group, critic = create_shared_training_models(
                    args,
                    pgs=SimpleNamespace(),
                    rollout_manager=SimpleNamespace(args=rollout_manager_args),
                    create_training_models_fn=_fake_create_training_models,
                    base_actor_cls=_FakeActorBase,
                )
                self.assertIsNone(critic)
                self.assertEqual(len(actor_group._actor_handlers), 2)

                # Named registry actor handle is strongly referenced until unbind_shared_actors().
                reg_key = ("slime_kl0_test", "job-ray-ep2")
                self.assertIn(reg_key, entrypoint._RAY_REGISTRY_HANDLES)
                reg_handle = entrypoint._RAY_REGISTRY_HANDLES[reg_key]
                self.assertIs(reg_handle, fake_ray.named_actors[reg_key])
                resolved = resolve_shared_actors("job-ray-ep2", namespace="slime_kl0_test", use_ray=True)
                self.assertEqual(len(resolved), 2)

                # Startup update_weights (mirrors slime/train.py:21).
                self.assertEqual(
                    fake_ray.get([h.update_weights.remote() for h in actor_group._actor_handlers]),
                    ["0", "0"],
                )

                # Grouped list[list[Sample]] matching upstream RolloutManager.
                round0 = [
                    [_FakeSample(index=0, prompt=[10, 11]), _FakeSample(index=1, prompt=[12, 13])],
                    [_FakeSample(index=2, prompt=[14, 15]), _FakeSample(index=3, prompt=[16, 17])],
                ]
                round1 = [
                    [_FakeSample(index=10, prompt=[10, 11]), _FakeSample(index=11, prompt=[12, 13])],
                    [_FakeSample(index=12, prompt=[14, 15]), _FakeSample(index=13, prompt=[16, 17])],
                ]
                ds = _GroupedDataSource([round0, round1])

                # Round 0 via top-level generate_shared_rollout using RolloutManager's deepcopied args.
                out0 = generate_shared_rollout(rollout_manager_args, rollout_id=0, data_source=ds)
                self.assertEqual(len(out0.samples), 2)
                state0 = raw_actors[0].get_kl0_state()
                self.assertIn("moe_backend", state0)
                self.assertEqual(state0["moe_backend"]["moe_dispatcher"], "deepep")
                self.assertEqual(state0["moe_backend"]["moe_expert_gemm"], "deepgemm")
                self.assertEqual(state0["moe_backend"]["moe_expert_gemm_backward"], "te")
                self.assertTrue(state0["moe_backend"]["moe_dispatcher_verified"])
                self.assertIsInstance(state0["moe_backend"]["deepgemm_jit_cache"], dict)
                self.assertTrue(all(isinstance(grp, list) and len(grp) == 2 for grp in out0.samples))
                for grp in out0.samples:
                    for sample in grp:
                        self.assertIsNone(sample.rollout_id)
                        self.assertEqual(sample.metadata["kl0_rollout_id"], 0)
                self.assertEqual(out0.metrics["kl0/weight_version"], 0)
                self.assertTrue(all(type(v) in (int, float) for v in out0.metrics.values()))

                # Simulated BatchBuilder.split_by_dp drops weight_versions/metadata; actor restores via evidence.
                for rank, actor in enumerate(raw_actors):
                    dp_batch = _split_by_dp_no_metadata(out0.samples, rank, 2)
                    self.assertNotIn("weight_versions", dp_batch)
                    actor.train_actor(0, dp_batch)
                    self.assertEqual(actor.get_kl0_state()["audit_reports"][0].bit_diffs, 0)

                self.assertEqual(
                    fake_ray.get([h.update_weights.remote() for h in actor_group._actor_handlers]),
                    ["1", "1"],
                )

                # Round 1 on updated weights.
                out1 = generate_shared_rollout(rollout_manager_args, rollout_id=1, data_source=ds)
                self.assertEqual(out1.metrics["kl0/weight_version"], 1)
                for rank, actor in enumerate(raw_actors):
                    dp_batch = _split_by_dp_no_metadata(out1.samples, rank, 2)
                    actor.train_actor(1, dp_batch)
                    reports = actor.get_kl0_state()["audit_reports"]
                    self.assertEqual([r.weight_version for r in reports], ["0", "1"])
                    self.assertTrue(all(r.exact for r in reports))
                    self.assertTrue(all(r.architecture.value == "homogeneous" for r in reports))
                    self.assertTrue(all(r.backend == "megatron" and r.mode.value == "single" for r in reports))

                # Unconditional cross-verification: EVEN IF batch carries weight_versions,
                # tampering with logprobs or weight_versions fails closed when trace_dir is set!
                tampered_lp = _split_by_dp_no_metadata(out0.samples, 0, 2)
                tampered_lp["weight_versions"] = [["0"], ["0"]]
                tampered_lp["log_probs"] = [list(lp) for lp in tampered_lp["rollout_log_probs"]]
                tampered_lp["rollout_log_probs"][0][0] -= 0.125
                with self.assertRaisesRegex(ValueError, "in-transit rollout logprob mismatch"):
                    audit_shared_rollout_data(
                        tampered_lp,
                        rollout_id=0,
                        rank=0,
                        weight_version="0",
                        trace_dir=args.kl0_trace_dir,
                    )

                tampered_ver = _split_by_dp_no_metadata(out0.samples, 0, 2)
                tampered_ver["weight_versions"] = [["99"], ["0"]]
                tampered_ver["log_probs"] = [list(lp) for lp in tampered_ver["rollout_log_probs"]]
                with self.assertRaisesRegex(ValueError, "in-transit weight_version mismatch"):
                    audit_shared_rollout_data(
                        tampered_ver,
                        rollout_id=0,
                        rank=0,
                        weight_version="0",
                        trace_dir=args.kl0_trace_dir,
                    )

                # Missing both weight_versions and trace_dir fails closed.
                bare_batch = _split_by_dp_no_metadata(out0.samples, 0, 2)
                bare_batch["log_probs"] = [list(lp) for lp in bare_batch["rollout_log_probs"]]
                with self.assertRaisesRegex(ValueError, "kl0_trace_dir is not configured"):
                    audit_shared_rollout_data(
                        bare_batch,
                        rollout_id=0,
                        rank=0,
                        weight_version="0",
                        trace_dir=None,
                    )

                # Unbinding kills the Ray registry actor and drops the strong reference.
                unbind_shared_actors("job-ray-ep2", namespace="slime_kl0_test", use_ray=True)
                self.assertNotIn(reg_key, entrypoint._RAY_REGISTRY_HANDLES)
                self.assertTrue(reg_handle.killed)
                self.assertNotIn(reg_key, fake_ray.named_actors)

    def test_serializable_tokenizer_and_reward_paths_survive_deepcopy_and_resolve_in_process(self):
        fake_megatron, _tracker = make_fake_megatron_kl0()
        load_calls: list[tuple[str, bool]] = []

        class _FakeTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(ch) for ch in text[:2]]

            def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
                return f"dec:{list(ids)}"

        def _fake_load_tokenizer(path: str, *, trust_remote_code: bool = True):
            load_calls.append((path, trust_remote_code))
            return _FakeTok()

        reward_path = f"{__name__}._serializable_test_reward_fn"
        load_fn_calls: list[str] = []

        def _fake_slime_load_fn(path: str):
            load_fn_calls.append(path)
            return _load_function(path)

        slime_proc = types.ModuleType("slime.utils.processing_utils")
        slime_proc.load_tokenizer = _fake_load_tokenizer
        slime_misc = types.ModuleType("slime.utils.misc")
        slime_misc.load_function = _fake_slime_load_fn

        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            args = _valid_args(
                tdir,
                kl0_actor_registry_name="job-serializable",
                kl0_tokenizer_path="/models/glm53-tok",
                kl0_reward_fn_path=reward_path,
                rollout_batch_size=2,
                rollout_max_response_len=2,
            )
            # Serializable string paths preserve args equality across deepcopy (validate_attachment).
            copied_args = copy.deepcopy(args)
            self.assertEqual(args, copied_args)

            # Initialize actor first (actor process), then resolve paths inside rollout process.
            with stub_modules({"megatron_kl0": fake_megatron}):
                actor_cls = create_shared_megatron_actor_cls(_FakeActorBase)
                actor = actor_cls(rank=0, world_size=1)
                actor.init(args, role="actor")
                bind_shared_actors([actor], registry_name="job-serializable", use_ray=False)

                ds = _GroupedDataSource(
                    [
                        [[_FakeSample(index=0, prompt="hi"), _FakeSample(index=1, prompt="ok")]],
                        [[_FakeSample(index=2, prompt="go")]],
                    ]
                )
                slime_rollout_types = types.ModuleType("slime.rollout.base_types")
                slime_rollout_types.RolloutFnTrainOutput = lambda samples, metrics=None: SimpleNamespace(
                    samples=samples, metrics=metrics
                )
                with stub_modules(
                    {
                        "slime": types.ModuleType("slime"),
                        "slime.utils": types.ModuleType("slime.utils"),
                        "slime.utils.processing_utils": slime_proc,
                        "slime.utils.misc": slime_misc,
                        "slime.rollout": types.ModuleType("slime.rollout"),
                        "slime.rollout.base_types": slime_rollout_types,
                    },
                ):
                    out0 = generate_shared_rollout(copied_args, rollout_id=0, data_source=ds)
                    self.assertEqual(load_calls, [("/models/glm53-tok", True)])
                    self.assertEqual(load_fn_calls, [reward_path])
                    self.assertEqual(out0.samples[0][0].reward, 4.0)
                    self.assertEqual(out0.samples[0][1].reward, 5.0)
                    self.assertTrue(out0.samples[0][0].response.startswith("dec:"))

                    # Tokenizer is cached on subsequent rollouts in the same process.
                    actor.train_actor(0, _split_by_dp_no_metadata(out0.samples, 0, 1))
                    actor.update_weights()
                    out1 = generate_shared_rollout(copied_args, rollout_id=1, data_source=ds)
                    self.assertEqual(len(load_calls), 1)
                    self.assertEqual(out1.samples[0][0].reward, 6.0)

            # Fallback to transformers.AutoTokenizer + stdlib importlib when slime is absent.
            entrypoint._TOKENIZER_CACHE.clear()
            hf_calls: list[tuple[str, bool]] = []
            fake_transformers = types.ModuleType("transformers")
            fake_transformers.AutoTokenizer = SimpleNamespace(
                from_pretrained=lambda p, trust_remote_code=True: (
                    hf_calls.append((p, trust_remote_code)) or _FakeTok()
                )
            )
            with patch("importlib.util.find_spec", return_value=None):
                with stub_modules(
                    {"megatron_kl0": fake_megatron, "transformers": fake_transformers, "slime": None},
                    absent=("slime.utils.processing_utils", "slime.utils.misc"),
                ):
                    actor_cls = create_shared_megatron_actor_cls(_FakeActorBase)
                    actor = actor_cls(rank=0, world_size=1)
                    actor.init(args, role="actor")
                    bind_shared_actors([actor], registry_name="job-serializable", use_ray=False)
                    ds = _GroupedDataSource([[[_FakeSample(index=9, prompt="xy")]]])
                    out = generate_shared_rollout(
                        _valid_args(
                            tdir,
                            kl0_actor_registry_name="job-serializable",
                            kl0_tokenizer_path="/models/hf-tok",
                            kl0_reward_fn_path=reward_path,
                            rollout_batch_size=1,
                            rollout_max_response_len=2,
                        ),
                        rollout_id=3,
                        data_source=ds,
                    )
                    self.assertEqual(hf_calls, [("/models/hf-tok", True)])
                    self.assertEqual(out.samples[0][0].reward, 13.0)

    def test_resolved_ray_actors_cache_hits_and_invalidates_on_unbind_and_rebind(self):
        fake_ray = _FakeRayModule()
        get_actor_calls: list[tuple[str, str]] = []
        orig_get_actor = fake_ray.get_actor

        def _counting_get_actor(name: str, *, namespace: str):
            get_actor_calls.append((namespace, name))
            return orig_get_actor(name, namespace=namespace)

        fake_ray.get_actor = _counting_get_actor  # type: ignore[method-assign]

        actors_v1 = [_FakeRayActorHandle(_FakeActorBase(rank=r, world_size=2)) for r in range(2)]
        actors_v2 = [_FakeRayActorHandle(_FakeActorBase(rank=r, world_size=2)) for r in range(2)]

        with stub_modules({"ray": fake_ray}):
            bind_shared_actors(actors_v1, registry_name="reg-cache", namespace="ns-cache", use_ray=True)
            # First lookup hits Ray; subsequent lookups hit _RESOLVED_RAY_ACTORS cache.
            r1 = resolve_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            r2 = resolve_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            r3 = resolve_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            self.assertEqual(r1, tuple(actors_v1))
            self.assertEqual(r2, r1)
            self.assertEqual(r3, r1)
            self.assertEqual(len(get_actor_calls), 1)

            # Unbind clears _RESOLVED_RAY_ACTORS so next resolve fails closed on missing actor.
            unbind_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            self.assertNotIn(("ns-cache", "reg-cache"), entrypoint._RESOLVED_RAY_ACTORS)
            with self.assertRaisesRegex(ValueError, "Failed to look up actor"):
                resolve_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            self.assertEqual(len(get_actor_calls), 2)

            # Rebind under the same name invalidates stale cache and returns the new actors.
            bind_shared_actors(actors_v2, registry_name="reg-cache", namespace="ns-cache", use_ray=True)
            r4 = resolve_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)
            self.assertEqual(r4, tuple(actors_v2))
            self.assertEqual(len(get_actor_calls), 3)
            unbind_shared_actors("reg-cache", namespace="ns-cache", use_ray=True)

    def test_prompt_tokenization_dedup_batch_decode_and_timing_metrics(self):
        fake_megatron, _tracker = make_fake_megatron_kl0()

        class _CountingBatchTok:
            def __init__(self) -> None:
                self.encode_calls: list[str] = []
                self.decode_calls: int = 0
                self.batch_decode_calls: list[tuple[list[list[int]], bool]] = []

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                self.encode_calls.append(text)
                return [ord(ch) for ch in text]

            def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
                self.decode_calls += 1
                return f"dec:{list(ids)}:skip={skip_special_tokens}"

            def batch_decode(self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = False) -> list[str]:
                seq_lists = [list(s) for s in sequences]
                self.batch_decode_calls.append((seq_lists, skip_special_tokens))
                return [f"dec:{s}:skip={skip_special_tokens}" for s in seq_lists]

        tok = _CountingBatchTok()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_megatron}):
            tdir = Path(tmp)
            args = _valid_args(
                tdir,
                kl0_actor_registry_name="job-dedup-batch",
                kl0_tokenizer=tok,
                rollout_batch_size=16,
                rollout_max_response_len=3,
            )
            actor_cls = create_shared_megatron_actor_cls(_FakeActorBase)
            actors = []
            for r in range(2):
                a = actor_cls(rank=r, world_size=2)
                a.init(args, role="actor")
                actors.append(a)
            bind_shared_actors(actors, registry_name="job-dedup-batch", use_ray=False)

            # 2 unique prompts x 8 copies each = 16 samples.
            group_a = [_FakeSample(index=i, prompt="alpha") for i in range(8)]
            group_b = [_FakeSample(index=8 + i, prompt="beta") for i in range(8)]
            ds = _GroupedDataSource([[group_a, group_b]])

            out = generate_shared_rollout(args, rollout_id=0, data_source=ds)

            # Prompt tokenization deduplicated: 2 unique prompts -> 2 encode calls instead of 16.
            self.assertEqual(tok.encode_calls, ["alpha", "beta"])
            # Response decoding used single batch_decode call, zero per-sample decode calls.
            self.assertEqual(tok.decode_calls, 0)
            self.assertEqual(len(tok.batch_decode_calls), 1)
            self.assertEqual(len(tok.batch_decode_calls[0][0]), 16)
            self.assertFalse(tok.batch_decode_calls[0][1])

            # Decoded text matches decode(..., skip_special_tokens=False) exactly.
            flat = [s for grp in out.samples for s in grp]
            for s in flat:
                expected = f"dec:{s.tokens[-s.response_length:]}:skip=False"
                self.assertEqual(s.response, expected)

            # Single atomic batch.json written instead of 16 per-sample files.
            batch_file = tdir / "traces" / "rollout-0" / "batch.json"
            self.assertTrue(batch_file.is_file())
            self.assertEqual(list(batch_file.parent.glob("sample-*.json")), [])

            # Lightweight scalar timing metrics present and float-typed.
            for metric_key in (
                "kl0/actor_rpc_ms",
                "kl0/evidence_save_ms",
                "kl0/driver_post_ms",
                "kl0/rollout_fn_ms",
            ):
                self.assertIn(metric_key, out.metrics)
                self.assertIsInstance(out.metrics[metric_key], float)
                self.assertGreaterEqual(out.metrics[metric_key], 0.0)
            self.assertTrue(all(type(v) in (int, float) for v in out.metrics.values()))

            # Post-rollout audit via batch.json passes cleanly across both EP ranks.
            for rank, actor in enumerate(actors):
                dp_batch = _split_by_dp_no_metadata(out.samples, rank, 2)
                actor.train_actor(0, dp_batch)
                self.assertTrue(actor.get_kl0_state()["audit_reports"][0].exact)

    def test_megatron_actor_runtime_env_forwards_track_a_opt_flags(self):
        env = {
            "MEGATRON_KL0_SHARED_PREFIX_PREFILL": "1",
            "MEGATRON_KL0_EOS_SYNC_INTERVAL": "4",
            "MEGATRON_KL0_DIRECT_DEEPEP_STREAM": "1",
            "MEGATRON_KL0_DIRECT_DEEPEP_GRAPH": "0",
        }
        got = entrypoint.megatron_actor_runtime_env(env)
        for key, expected in env.items():
            self.assertEqual(got[key], expected)


class TestDeadlockFreeMultiRankAndSeeds(unittest.TestCase):
    def _make_barrier_actors(self, tmp_dir: Path, world_size: int = 2):
        hub = _ThreadedBarrierCollective(world_size)
        actor_cls = create_shared_megatron_actor_cls(_FakeActorBase)
        actors = []
        for rank in range(world_size):
            actor = actor_cls(rank=rank, world_size=world_size, collective_min_max=hub.reducer_for_rank(rank))
            args = _valid_args(tmp_dir, rank=rank, local_rank=rank, world_size=world_size)
            actor.init(args, role="actor")
            actors.append(actor)
        return actors, hub

    def _run_concurrent(self, fns):
        results = [None] * len(fns)
        errors = [None] * len(fns)

        def _worker(idx, fn):
            try:
                results[idx] = fn()
            except Exception as exc:
                errors[idx] = exc

        threads = [threading.Thread(target=_worker, args=(i, fn)) for i, fn in enumerate(fns)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=4.0)
            self.assertFalse(t.is_alive(), "rank thread deadlocked instead of participating in collective preflight")
        return results, errors

    def test_single_rank_state_and_version_errors_coordinate_without_deadlock(self):
        fake_megatron, _tracker = make_fake_megatron_kl0()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_megatron}):
            # Case 1: Only rank 0 has pending_version_bump=True; rank 1 is clean.
            actors, hub = self._make_barrier_actors(Path(tmp), world_size=2)
            actors[0]._kl0_pending_version_bump = True
            _, errors = self._run_concurrent(
                [
                    lambda a=a: a.generate_shared_rollout(
                        {f"q{a.rank}": [1, 2]},
                        rollout_id=0,
                        response_length=2,
                        seed=a.rank,
                    )
                    for a in actors
                ]
            )
            self.assertEqual(hub.calls, 1)
            self.assertTrue(all(isinstance(e, CollectiveSyncError) for e in errors))

            # Case 2: Only rank 1 has expected_weight_version mismatch.
            actors, hub = self._make_barrier_actors(Path(tmp), world_size=2)
            _, errors = self._run_concurrent(
                [
                    lambda a=a: a.generate_shared_rollout(
                        {f"q{a.rank}": [1, 2]},
                        rollout_id=0,
                        response_length=2,
                        seed=a.rank,
                        expected_weight_version="99" if a.rank == 1 else "0",
                    )
                    for a in actors
                ]
            )
            self.assertEqual(hub.calls, 1)
            self.assertTrue(all(isinstance(e, CollectiveSyncError) for e in errors))

            # Case 3: Only rank 0 is tainted; rank 1 is healthy.
            actors, hub = self._make_barrier_actors(Path(tmp), world_size=2)
            actors[0].mark_kl0_tainted("rank-0 fault")
            _, errors = self._run_concurrent(
                [
                    lambda a=a: a.generate_shared_rollout(
                        {f"q{a.rank}": [1, 2]},
                        rollout_id=0,
                        response_length=2,
                        seed=a.rank,
                    )
                    for a in actors
                ]
            )
            self.assertEqual(hub.calls, 1)
            self.assertTrue(all(isinstance(e, CollectiveSyncError) for e in errors))

            # Case 4: update_weights() when only rank 0 trained (pending_version_bump skew).
            # Both ranks raise CollectiveSyncError AND neither rank mutates weight_version!
            actors, hub = self._make_barrier_actors(Path(tmp), world_size=2)
            actors[0]._kl0_pending_version_bump = True
            actors[1]._kl0_pending_version_bump = False
            _, errors = self._run_concurrent([lambda a=a: a.update_weights() for a in actors])
            self.assertEqual(hub.calls, 1)
            self.assertTrue(all(isinstance(e, CollectiveSyncError) for e in errors))
            self.assertEqual([a.kl0_weight_version for a in actors], ["0", "0"])

    def test_fixed_rank_seed_stride_is_collision_free(self):
        # Even when pad_to exceeds 4096 (e.g., 70000), rollout_sequential's seed_base + b never collides.
        pad_to = 70_000
        world_size = 4
        ranges: list[tuple[int, int]] = []
        for rollout_id in range(3):
            for rank in range(world_size):
                base = _fixed_rank_seed(42, rollout_id, rank, world_size, pad_to)
                ranges.append((base, base + pad_to - 1))
        ranges.sort()
        for prev, curr in zip(ranges, ranges[1:], strict=False):
            self.assertLess(prev[1], curr[0], f"seed intervals overlapped: {prev} vs {curr}")

    def test_multinode_8gpu_and_16gpu_rank_resolution_sharding_and_preflight(self):
        # 2-node x 8-GPU (16 total ranks): node 1 global ranks 8..15 must map to local_rank 0..7.
        with patch.dict("os.environ", {}, clear=False):
            import os

            saved_lr = os.environ.pop("LOCAL_RANK", None)
            try:
                for global_rank in range(16):
                    actor = SimpleNamespace(
                        _rank=global_rank,
                        _world_size=16,
                        args=SimpleNamespace(actor_num_nodes=2, actor_num_gpus_per_node=8),
                    )
                    rank, local_rank, world_size = _resolve_actor_rank_world(actor)
                    self.assertEqual(rank, global_rank)
                    self.assertEqual(local_rank, global_rank % 8)
                    self.assertEqual(world_size, 16)

                # Explicit 8-GPU single-node resolution with no _world_size attribute on actor.
                actor8 = SimpleNamespace(
                    _rank=7,
                    args=SimpleNamespace(actor_num_nodes=1, actor_num_gpus_per_node=8),
                )
                self.assertEqual(_resolve_actor_rank_world(actor8), (7, 7, 8))
            finally:
                if saved_lr is not None:
                    os.environ["LOCAL_RANK"] = saved_lr

        # EP=8 and EP=16 shard planning across 64 requests (B=64).
        req_ids = [f"r0-idx{i}" for i in range(64)]
        prompts = [[10, 11, i] for i in range(64)]
        budgets = [512] * 64
        seeds = [1000 + i for i in range(64)]
        for ws in (8, 16):
            fixed_plan = plan_fixed_ep_shards(req_ids, prompts, world_size=ws)
            self.assertEqual(len(fixed_plan.shards), ws)
            self.assertEqual(fixed_plan.pad_to, 64 // ws)
            self.assertEqual(sum(len(s.request_ids) for s in fixed_plan.shards), 64)

            cont_plan = plan_continuous_ep_shards(req_ids, prompts, budgets, seeds, world_size=ws)
            self.assertEqual(len(cont_plan.shards), ws)
            self.assertEqual(sum(len(s.requests) for s in cont_plan.shards), 64)

        # 16-rank concurrent preflight + rollout executes cleanly with zero deadlock.
        fake_megatron, _tracker = make_fake_megatron_kl0()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_megatron}):
            actors, hub = self._make_barrier_actors(Path(tmp), world_size=16)
            results, errors = self._run_concurrent(
                [
                    lambda a=a: a.generate_shared_rollout(
                        {f"q{a.rank}": [1, 2, a.rank]},
                        rollout_id=0,
                        response_length=2,
                        seed=_fixed_rank_seed(42, 0, a.rank, 16, 4),
                    )
                    for a in actors
                ]
            )
            self.assertTrue(all(e is None for e in errors), f"unexpected errors: {errors}")
            self.assertEqual(hub.calls, 1)
            self.assertEqual(len(results), 16)
            self.assertTrue(all(r["weight_version"] == "0" for r in results))

    def test_resolve_eos_token_ids_handles_cli_csv_empty_and_rejects_invalid(self):
        self.assertEqual(_resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids=None)), ())
        self.assertEqual(_resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids="")), ())
        self.assertEqual(
            _resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids="154820, 154827,154829")),
            (154820, 154827, 154829),
        )
        self.assertEqual(_resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids=[1, 2])), (1, 2))
        self.assertEqual(_resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids=154820)), (154820,))
        with self.assertRaises(ValueError):
            _resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids="154820,abc"))
        with self.assertRaises(ValueError):
            _resolve_eos_token_ids(SimpleNamespace(kl0_eos_token_ids=[-1]))

    def test_broken_slime_import_is_not_swallowed(self):
        fake_megatron, _tracker = make_fake_megatron_kl0()
        with patch("importlib.util.find_spec", return_value=SimpleNamespace(name="slime")):
            with stub_modules({"slime": None, "slime.rollout": None, "slime.rollout.base_types": None}):
                with self.assertRaises(ImportError):
                    _make_rollout_fn_output([], metrics=None)

            actor = SimpleNamespace(
                model=[_FakeModel()],
                rank=0,
                local_rank=0,
                world_size=1,
                args=SimpleNamespace(kl0_run_dir="/tmp/kl0_broken_slime_test"),
                optimizer=None,
                opt_param_scheduler=None,
                tokenizer=None,
            )
            with stub_modules(
                {
                    "megatron_kl0": fake_megatron,
                    "slime": None,
                    "slime.backends": None,
                    "slime.backends.megatron_utils": None,
                },
            ):
                with self.assertRaises(ImportError):
                    build_runtime_context_from_actor(actor)


@unittest.skipUnless(
    importlib.util.find_spec("megatron_kl0") is not None,
    "requires megatron-kl0==0.2.0 to be importable",
)
class TestRealMegatronKL0Integration(unittest.TestCase):
    """Two-package CPU integration against the real megatron_kl0==0.2.0 package."""

    def test_real_megatron_kl0_fixed_and_continuous_roundtrip(self):
        import megatron_kl0
        import megatron_kl0.engine as real_engine_mod

        api = load_megatron_kl0()
        self.assertEqual(api.version, "0.2.0")
        self.assertIs(api.KL0Engine, megatron_kl0.KL0Engine)
        self.assertIs(api.RuntimeContext, megatron_kl0.RuntimeContext)
        self.assertIs(api.KL0Config, megatron_kl0.KL0Config)

        fake_report = SimpleNamespace(uninstalled=False, uninstall=Mock())
        continuous_calls: list[dict] = []

        def _fake_install(model, cfg, **_kw):
            self.assertIsInstance(model, _FakeModel)
            self.assertIsInstance(cfg, megatron_kl0.KL0Config)
            return fake_report

        def _fake_run_rollout(ctx, cfg, backend_name, prompts, max_new_tokens, seed=0, **_kw):
            self.assertIsInstance(ctx, megatron_kl0.RuntimeContext)
            self.assertIsInstance(cfg, megatron_kl0.KL0Config)
            return default_generate(ctx, cfg, prompts, max_new_tokens, seed)

        def _fake_rollout_continuous(
            ctx, cfg, backend_name, requests, *, slot_capacity=0, per_request_rng=False, **_kw
        ):
            self.assertIsInstance(ctx, megatron_kl0.RuntimeContext)
            self.assertIsInstance(cfg, megatron_kl0.KL0Config)
            self.assertTrue(all(isinstance(r, megatron_kl0.RolloutRequest) for r in requests))
            continuous_calls.append(
                {
                    "slot_capacity": slot_capacity,
                    "per_request_rng": per_request_rng,
                    "seeds": [r.seed for r in requests],
                    "request_ids": [r.request_id for r in requests],
                }
            )
            return default_generate_continuous(
                ctx,
                cfg,
                requests,
                slot_capacity=slot_capacity,
                per_request_rng=per_request_rng,
            )

        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            with (
                patch.object(real_engine_mod, "install_kl0", side_effect=_fake_install),
                patch.object(real_engine_mod, "run_rollout", side_effect=_fake_run_rollout),
                patch.object(real_engine_mod, "rollout_continuous", side_effect=_fake_rollout_continuous),
            ):
                # Continuous mode through real KL0Engine + RolloutRequest + make_request_seed + evidence audit.
                args = _valid_args(
                    tdir,
                    kl0_config=None,
                    kl0_actor_registry_name="job-real-two-pkg",
                    kl0_continuous_batching=True,
                    kl0_slot_capacity=4,
                    rollout_batch_size=2,
                    rollout_max_response_len=2,
                )
                actor_cls = create_shared_megatron_actor_cls(_FakeActorBase)
                actor = actor_cls(rank=0, world_size=1)
                actor.init(args, role="actor")
                bind_shared_actors([actor], registry_name="job-real-two-pkg", use_ray=False)
                try:
                    ds = _GroupedDataSource(
                        [
                            [[_FakeSample(index=0, prompt=[10, 11]), _FakeSample(index=1, prompt=[12, 13])]],
                        ]
                    )
                    out0 = generate_shared_rollout(args, rollout_id=0, data_source=ds)
                    self.assertEqual(len(continuous_calls), 1)
                    self.assertTrue(continuous_calls[0]["per_request_rng"])
                    self.assertEqual(continuous_calls[0]["slot_capacity"], 4)
                    self.assertEqual(len(set(continuous_calls[0]["seeds"])), 2)

                    dp_batch = _split_by_dp_no_metadata(out0.samples, 0, 1)
                    actor.train_actor(0, dp_batch)
                    reports = actor.get_kl0_state()["audit_reports"]
                    self.assertEqual(len(reports), 1)
                    self.assertTrue(reports[0].exact)
                    self.assertEqual(reports[0].bit_diffs, 0)
                    self.assertEqual(actor.update_weights(), "1")

                    # Fixed mode through the same real KL0Engine.
                    fixed_out = actor.generate_shared_rollout(
                        {"req-a": [7, 8]},
                        rollout_id=1,
                        response_length=2,
                        seed=42,
                    )
                    self.assertEqual(fixed_out["weight_version"], "1")
                    self.assertEqual(len(fixed_out["traces"]), 1)
                    self.assertEqual(fixed_out["traces"][0]["request_id"], "req-a")
                    self.assertEqual(len(fixed_out["traces"][0]["tokens"]), 4)
                    actor.close_kl0()
                    fake_report.uninstall.assert_called_once()
                finally:
                    unbind_shared_actors("job-real-two-pkg", use_ray=False)


if __name__ == "__main__":
    unittest.main()
