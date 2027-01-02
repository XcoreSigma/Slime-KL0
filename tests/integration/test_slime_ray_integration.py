"""CPU integration tests for slime/Ray shared Megatron actors and dual-engine hooks.

These tests verify adapter contracts, EP lockstep sharding/pre-flight checks,
two-round update versioning, exception tainting, and audit-only dual-engine hooks
using deterministic CPU doubles. Real GPU/Ray/NCCL execution is verified separately.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from slime_kl0 import Trace, compare
from slime_kl0.backends.megatron import (
    CollectiveSyncError,
    SharedGenerationError,
    SharedMegatronSession,
    coordinate_preflight,
    shared_megatron,
)
from slime_kl0.cli import main as cli_main
from slime_kl0.integrations.slime import (
    DualEngineAuditError,
    DualEngineAuditRecorder,
    SharedAuditError,
    apply_trace_to_sample,
    create_shared_megatron_actor_cls,
    extract_prompt_tokens,
    from_sample,
    make_rollout_data_postprocess_hook,
    make_rollout_sample_hook,
    make_shared_rollout_fn,
    make_shared_rollout_postprocess_hook,
    plan_continuous_ep_shards,
    plan_fixed_ep_shards,
    training_traces_from_rollout_data,
)

from ._module_stubs import stub_modules
from ._fake_megatron_kl0 import FakeKL0Config, default_generate, make_fake_megatron_kl0


class _Vec(list):
    def tolist(self):
        return list(self)


class _FakeModel:
    """Minimal stateful model double whose outputs depend on in-place weight_step."""

    def __init__(self) -> None:
        self.training = True
        self.weight_step = 0
        self.config = SimpleNamespace(num_layers=4)

    def train(self, mode: bool = True) -> "_FakeModel":
        self.training = bool(mode)
        return self

    def eval(self) -> "_FakeModel":
        self.training = False
        return self

    def logprobs_for(self, prompt: Sequence[int], response: Sequence[int]) -> list[float]:
        # Deterministic FP32-exact formula tied to live in-place model weights.
        base = -0.25 * (self.weight_step + 1)
        return [base - 0.0625 * ((tok + idx + len(prompt)) % 7) for idx, tok in enumerate(response)]


class _FakeInstallReport(dict):
    def __init__(self) -> None:
        super().__init__({"installed": True})
        self.uninstall_calls = 0

    def __enter__(self) -> "_FakeInstallReport":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()

    def uninstall(self) -> int:
        self.uninstall_calls += 1
        return 1


class _FakeSample:
    class Status:
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    def __init__(self, *, index: int, prompt: Sequence[int] | str, max_new_tokens: int | None = None) -> None:
        self.index = index
        self.prompt = prompt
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


class _FakeDataSource:
    def __init__(self, batches: Sequence[Sequence[_FakeSample]]) -> None:
        self._batches = [list(b) for b in batches]
        self._cursor = 0

    def get_samples(self, batch_size: int) -> list[_FakeSample]:
        batch = self._batches[self._cursor]
        self._cursor += 1
        return batch[:batch_size]


class _FakeMegatronTrainRayActorBase:
    """Minimal stand-in matching slime MegatronTrainRayActor lifecycle signatures."""

    def __init__(self, rank: int, world_size: int, run_dir: Path) -> None:
        self.rank = rank
        self.local_rank = rank
        self.world_size = world_size
        self._run_dir = run_dir
        self.args = None
        self.role = None
        self.model = None
        self.optimizer = None
        self.opt_param_scheduler = None
        self.rollout_data_postprocess = None
        self.sleep_calls = 0
        self.wake_calls = 0
        self.train_calls: list[int] = []
        self.super_update_weights_calls = 0

    def init(self, args, role: str, with_ref: bool = False, with_opd_teacher: bool = False) -> int:
        self.args = args
        self.role = role
        self.model = [_FakeModel()]
        self.optimizer = SimpleNamespace(step=lambda: None)
        self.opt_param_scheduler = SimpleNamespace()
        return getattr(args, "start_rollout_id", 0) or 0

    def train_actor(self, rollout_id: int, rollout_data: dict, external_data=None) -> None:
        # Mirrors slime actor.py: compute pre-update log_probs -> postprocess -> train() updates weights.
        model = self.model[0]
        computed_lps = []
        for toks, n in zip(rollout_data["tokens"], rollout_data["response_lengths"], strict=True):
            prompt = toks[:-n]
            resp = toks[-n:]
            computed_lps.append(model.logprobs_for(prompt, resp))
        rollout_data["log_probs"] = computed_lps
        if self.rollout_data_postprocess is not None:
            self.rollout_data_postprocess(self.args, rollout_id, rollout_data)
        # In-place optimizer update on the shared model instance.
        model.weight_step += 1
        self.train_calls.append(rollout_id)

    def update_weights(self):
        self.super_update_weights_calls += 1
        return "external"

    def sleep(self) -> None:
        self.sleep_calls += 1

    def wake_up(self) -> None:
        self.wake_calls += 1


class _LockstepCollectiveHub:
    """Simulates cross-rank MIN/MAX pre-flight all-reduce across N local actor doubles."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.vectors: list[list[int]] = []

    def reducer_for_rank(self, rank: int):
        def _reduce(vec: Sequence[int]) -> tuple[list[int], list[int]]:
            self.vectors.append(list(vec))
            if len(self.vectors) == self.world_size:
                batch = self.vectors
                self.vectors = []
                mins = [min(col) for col in zip(*batch, strict=True)]
                maxs = [max(col) for col in zip(*batch, strict=True)]
                return mins, maxs
            return list(vec), list(vec)

        return _reduce


def _build_rollout_data_for_rank(samples: Sequence[_FakeSample], rank: int, world_size: int) -> dict:
    # Mimic BatchBuilder.split_by_dp assigning local samples per rank.
    local = [s for idx, s in enumerate(samples) if idx % world_size == rank]
    if not local:
        local = [samples[0]]
    return {
        "tokens": [list(s.tokens) for s in local],
        "response_lengths": [s.response_length for s in local],
        "rollout_log_probs": [list(s.rollout_log_probs) for s in local],
        "loss_masks": [list(s.loss_mask) for s in local],
        "weight_versions": [list(s.weight_versions) for s in local],
        "kl0_request_ids": [s.metadata["kl0_request_id"] for s in local],
    }


def _fake_run_rollout(ctx, cfg, backend, prompts, resp_len, seed):
    model = ctx.model
    seqs = []
    lps = []
    for idx, prompt in enumerate(prompts):
        resp = [100 + model.weight_step * 10 + ((seed + idx + step) % 5) for step in range(resp_len)]
        seqs.append(_Vec([*prompt, *resp]))
        lps.append(_Vec(model.logprobs_for(prompt, resp)))
    return SimpleNamespace(seqs=seqs, sampler_logprobs=lps, rollout_ms=1.0, prefill_ms=0.4, decode_ms=0.6)


def _fake_rollout_continuous(ctx, cfg, backend, requests, *, slot_capacity, per_request_rng=False):
    if not per_request_rng:
        raise AssertionError("shared continuous rollout must pass per_request_rng=True")
    model = ctx.model
    completed = []
    for req in requests:
        resp_len = min(req.max_new_tokens, 2)
        resp = [200 + model.weight_step * 10 + ((req.seed + step) % 7) for step in range(resp_len)]
        stop_reason = "eos" if resp_len < req.max_new_tokens else "max_tokens"
        completed.append(
            SimpleNamespace(
                request_id=req.request_id,
                tokens=_Vec([*req.prompt, *resp]),
                sampler_logprobs=_Vec(model.logprobs_for(req.prompt, resp)),
                prompt_len=len(req.prompt),
                response_len=resp_len,
                stop_reason=stop_reason,
            )
        )
    return SimpleNamespace(completed=completed, metrics=SimpleNamespace(slot_capacity=slot_capacity))


class TestSampleAndPreflightGuards(unittest.TestCase):
    def test_sample_backfill_and_from_sample_roundtrip(self):
        sample = _FakeSample(index=7, prompt=[10, 11])
        self.assertEqual(extract_prompt_tokens(sample), (10, 11))

        text_sample = _FakeSample(index=8, prompt="hello")
        tok = SimpleNamespace(
            encode=lambda text, add_special_tokens=False: [4, 5],
            decode=lambda ids, skip_special_tokens=False: f"tok:{ids}",
        )
        self.assertEqual(extract_prompt_tokens(text_sample, tokenizer=tok), (4, 5))

        trace = Trace("req-7", "3", (10, 11, 20, 21), (-0.5, -0.25))
        apply_trace_to_sample(sample, trace, rollout_id=2, tokenizer=tok, stop_reason="eos")
        self.assertIsNone(sample.rollout_id)
        self.assertEqual(sample.metadata["kl0_rollout_id"], 2)
        self.assertEqual(sample.metadata["kl0_backend"], "megatron")
        self.assertEqual(sample.metadata["kl0_architecture"], "homogeneous")
        self.assertEqual(sample.metadata["kl0_engine_mode"], "single")
        self.assertEqual(sample.status, _FakeSample.Status.COMPLETED)
        self.assertEqual(sample.response, "tok:[20, 21]")
        self.assertEqual(sample.metadata["kl0_weight_version"], "3")
        self.assertEqual(from_sample(sample, request_id="req-7"), trace)

    def test_training_traces_reject_missing_rollout_or_version_mismatch(self):
        base = {
            "tokens": [[1, 2, 3]],
            "response_lengths": [2],
            "rollout_log_probs": [[-0.5, -0.25]],
            "log_probs": [[-0.5, -0.25]],
            "loss_masks": [[1, 1]],
            "weight_versions": [["1"]],
            "kl0_request_ids": ["q0"],
        }
        pairs = training_traces_from_rollout_data(base, weight_version="1")
        self.assertEqual(compare(*pairs[0]).bit_diffs, 0)

        no_rollout = dict(base)
        del no_rollout["rollout_log_probs"]
        with self.assertRaisesRegex(ValueError, "rollout_log_probs"):
            training_traces_from_rollout_data(no_rollout, weight_version="1")

        bad_ver = dict(base, weight_versions=[["0"]])
        with self.assertRaisesRegex(ValueError, "weight_version"):
            training_traces_from_rollout_data(bad_ver, weight_version="1")

        masked = dict(base, loss_masks=[[1, 0]])
        with self.assertRaisesRegex(ValueError, "masked"):
            training_traces_from_rollout_data(masked, weight_version="1")

    def test_preflight_catches_fixed_padded_count_and_continuous_slot_capacity_mismatch(self):
        # Negative case 1: fixed rollout disagrees on padded batch size (rank 0 padded=2 vs rank 1 padded=1).
        def _fixed_mismatch_reducer(vec):
            return [1, vec[1], vec[2], 1, vec[4], vec[5], vec[6]], [1, vec[1], vec[2], 2, vec[4], vec[5], vec[6]]

        with self.assertRaisesRegex(CollectiveSyncError, "padded batch size"):
            coordinate_preflight(
                local_ok=True,
                weight_version="0",
                response_length=4,
                step_shape=2,
                backend="piecewise_graph",
                mode="fixed",
                collective_min_max=_fixed_mismatch_reducer,
            )

        # Negative case 2: continuous rollout disagrees on slot_capacity (rank 0 cap=16 vs rank 1 cap=8).
        def _cont_mismatch_reducer(vec):
            return [1, vec[1], 0, 8, vec[4], vec[5], vec[6]], [1, vec[1], 0, 16, vec[4], vec[5], vec[6]]

        with self.assertRaisesRegex(CollectiveSyncError, "slot_capacity"):
            coordinate_preflight(
                local_ok=True,
                weight_version="0",
                response_length=0,
                step_shape=16,
                backend="piecewise_graph",
                mode="continuous",
                collective_min_max=_cont_mismatch_reducer,
            )

        # Negative case 3: another EP rank failed local pre-flight (ok=0).
        with self.assertRaisesRegex(CollectiveSyncError, "failed pre-flight"):
            coordinate_preflight(
                local_ok=True,
                weight_version="0",
                response_length=4,
                step_shape=2,
                backend="piecewise_graph",
                mode="fixed",
                collective_min_max=lambda vec: ([0, 0, 0, 0, 0, 0, 0], list(vec)),
            )

    def test_session_rejects_bound_version_override_and_blocks_before_collective(self):
        fake_mod, tracker = make_fake_megatron_kl0()
        model = _FakeModel()
        ctx = SimpleNamespace(
            model=model,
            rank=0,
            run_dir=Path("/tmp/test_bound_session"),
            args=SimpleNamespace(tensor_model_parallel_size=1, rollout_temperature=1),
        )

        # Fixed padded-count mismatch aborts BEFORE KL0Engine.generate is entered.
        def _mismatch_padded(vec):
            return [1, vec[1], vec[2], 1, vec[4], vec[5], vec[6]], [1, vec[1], vec[2], 3, vec[4], vec[5], vec[6]]

        with stub_modules({"megatron_kl0": fake_mod}):
            with SharedMegatronSession(ctx, FakeKL0Config(), initial_weight_version="0", collective_min_max=_mismatch_padded) as sess:
                with self.assertRaisesRegex(CollectiveSyncError, "padded batch size"):
                    sess.generate({"q0": [1, 2]}, response_length=2, seed=7, pad_to=3, sync_preflight=True)
                self.assertEqual(len(tracker.generate_calls), 0)

            # Continuous slot_capacity mismatch aborts BEFORE KL0Engine.generate_continuous is entered.
            def _mismatch_cap(vec):
                return [1, vec[1], 0, 4, vec[4], vec[5], vec[6]], [1, vec[1], 0, 16, vec[4], vec[5], vec[6]]

            with SharedMegatronSession(ctx, FakeKL0Config(), initial_weight_version="0", collective_min_max=_mismatch_cap) as sess:
                with self.assertRaisesRegex(CollectiveSyncError, "slot_capacity"):
                    sess.generate_continuous([("q0", [1, 2], 4, 7)], slot_capacity=16, sync_preflight=True)
                self.assertEqual(len(tracker.continuous_calls), 0)

            # Bound session rejects arbitrary weight_version override in both fixed and continuous modes.
            with SharedMegatronSession(ctx, FakeKL0Config(), initial_weight_version="0") as sess:
                with self.assertRaisesRegex(ValueError, "cannot override bound weight_version"):
                    sess.generate({"q0": [1, 2]}, weight_version="99", response_length=2, seed=7)
                with self.assertRaisesRegex(ValueError, "cannot override bound weight_version"):
                    sess.generate_continuous([("q0", [1, 2], 4, 7)], weight_version="99", slot_capacity=4)
                # Advancing version transitions cleanly.
                self.assertEqual(sess.advance_weight_version(), "1")
                traces = sess.generate({"q0": [1, 2]}, response_length=2, seed=7)
                self.assertEqual(traces[0].weight_version, "1")
                sess.on_world_reset(destroy=True)
            self.assertEqual(tracker.reset_sync_calls, [True])

            # Original single-machine shared_megatron context manager remains unbound and caller-driven.
            with shared_megatron(ctx, FakeKL0Config()) as generate:
                t1 = generate({"q0": [1, 2]}, weight_version="v-custom", response_length=2, seed=7)
                self.assertEqual(t1[0].weight_version, "v-custom")


class TestSharedMegatronRayLoop(unittest.TestCase):
    def _make_ep4_actors(self, tmp_dir: Path, *, strict_audit: bool = True):
        actor_cls = create_shared_megatron_actor_cls(_FakeMegatronTrainRayActorBase)
        world_size = 4
        actors = []
        for rank in range(world_size):
            actor = actor_cls(rank=rank, world_size=world_size, run_dir=tmp_dir)
            args = SimpleNamespace(
                rank=rank,
                local_rank=rank,
                world_size=world_size,
                tensor_model_parallel_size=1,
                rollout_temperature=1,
                start_rollout_id=0,
                update_weight_start_version=0,
                rollout_batch_size=5,
                rollout_max_response_len=3,
                kl0_run_dir=str(tmp_dir),
                kl0_config=FakeKL0Config(),
                kl0_backend="megatron",
                kl0_policy="strict" if strict_audit else "report",
            )
            actor.init(args, role="actor")
            actors.append(actor)
        return actors

    def test_two_round_standard_ray_loop_ep4_shared_instance(self):
        fake_mod, tracker = make_fake_megatron_kl0()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_mod}):
            actors = self._make_ep4_actors(Path(tmp))
            initial_model_ids = [id(a.model[0]) for a in actors]

            # Startup update_weights() (matches slime/train.py:21) keeps initial version "0".
            startup_versions = [a.update_weights() for a in actors]
            self.assertEqual(startup_versions, ["0", "0", "0", "0"])

            # 5 samples across 4 EP ranks -> uneven sharding (rank 0 gets 2, ranks 1..3 pad 1->2).
            round0_samples = [_FakeSample(index=i, prompt=[10 + i, 20 + i]) for i in range(5)]
            round1_samples = [_FakeSample(index=100 + i, prompt=[10 + i, 20 + i]) for i in range(5)]
            data_source = _FakeDataSource([round0_samples, round1_samples])

            generate_rollout = make_shared_rollout_fn(
                actors,
                response_length=3,
                seed_base=42,
                reward_fn=lambda _args, s: float(sum(s.tokens[-s.response_length :])),
            )

            # --- Round 0: rollout -> pre-update audit + train -> update_weights ---
            out0 = generate_rollout(actors[0].args, rollout_id=0, data_source=data_source)
            self.assertEqual(len(out0.samples), 5)
            self.assertEqual(out0.metrics["kl0/weight_version"], 0)
            self.assertTrue(all(type(v) in (int, float) for v in out0.metrics.values()))
            self.assertEqual([a.get_kl0_state()["model_id"] for a in actors], initial_model_ids)
            # Every rank executed padded batch size 2 in lockstep (4 calls, each with 2 prompts).
            self.assertEqual(len(tracker.generate_calls), 4)
            for call in tracker.generate_calls:
                self.assertEqual(len(call[2]), 2)
            for idx, sample in enumerate(out0.samples):
                self.assertIsNone(sample.rollout_id)
                self.assertEqual(sample.metadata["kl0_rollout_id"], 0)
                self.assertEqual(sample.weight_versions, ["0"])
                self.assertEqual(sample.response_length, 3)
                self.assertIsNotNone(sample.reward)
                # Backfilled sample passes from_sample() cleanly.
                trace = from_sample(sample, request_id=sample.metadata["kl0_request_id"])
                self.assertEqual(trace.weight_version, "0")
                self.assertEqual(sample.index, idx)

            # Train all 4 actors (pre-update postprocess hook verifies bit-exact parity before opt.step).
            for rank, actor in enumerate(actors):
                actor.train_actor(0, _build_rollout_data_for_rank(out0.samples, rank, 4))
                self.assertEqual(actor.model[0].weight_step, 1)
                self.assertEqual(actor.get_kl0_state()["audit_reports"][0].bit_diffs, 0)

            # Generating BEFORE update_weights() must fail closed (stale version guard).
            with self.assertRaisesRegex(CollectiveSyncError, "without advancing weight_version"):
                actors[0].generate_shared_rollout({"q": [1, 2]}, rollout_id=1, response_length=3)

            # Post-round-0 update_weights advances version "0" -> "1" without refit/re-install.
            v1 = [a.update_weights() for a in actors]
            self.assertEqual(v1, ["1", "1", "1", "1"])

            # --- Round 1: rollout on updated weights -> pre-update audit + train -> update_weights ---
            out1 = generate_rollout(actors[0].args, rollout_id=1, data_source=data_source)
            self.assertEqual(out1.metrics["kl0/weight_version"], 1)
            self.assertTrue(all(type(v) in (int, float) for v in out1.metrics.values()))
            self.assertEqual([a.get_kl0_state()["model_id"] for a in actors], initial_model_ids)
            # Updated weights produce strictly different tokens/logprobs than round 0.
            self.assertNotEqual(out0.samples[0].tokens, out1.samples[0].tokens)
            self.assertNotEqual(out0.samples[0].rollout_log_probs, out1.samples[0].rollout_log_probs)

            for rank, actor in enumerate(actors):
                actor.train_actor(1, _build_rollout_data_for_rank(out1.samples, rank, 4))
                self.assertEqual(actor.model[0].weight_step, 2)
                reports = actor.get_kl0_state()["audit_reports"]
                self.assertEqual(len(reports), 2)
                self.assertEqual([r.weight_version for r in reports], ["0", "1"])
                self.assertTrue(all(r.exact for r in reports))

            v2 = [a.update_weights() for a in actors]
            self.assertEqual(v2, ["2", "2", "2", "2"])
            self.assertEqual([id(a.model[0]) for a in actors], initial_model_ids)
            self.assertEqual(tracker.open_calls, 4)
            self.assertTrue(all(a.super_update_weights_calls == 0 for a in actors))

            # sleep/wake_up are explicitly unsupported in shared mode; close_kl0 closes idempotently.
            with self.assertRaises(NotImplementedError):
                actors[0].sleep()
            with self.assertRaises(NotImplementedError):
                actors[0].wake_up()
            for actor in actors:
                actor.close_kl0()
                actor.close_kl0()
            self.assertEqual([eng.closed_count for eng in tracker.engines], [1, 1, 1, 1])

    def test_continuous_ep4_with_idle_ranks_participating_in_lockstep(self):
        fake_mod, tracker = make_fake_megatron_kl0()
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_mod}):
            actors = self._make_ep4_actors(Path(tmp))
            # Only 2 prompts across 4 EP ranks -> ranks 2 & 3 receive [] and still participate!
            samples = [
                _FakeSample(index=0, prompt=[1, 2, 3], max_new_tokens=4),
                _FakeSample(index=1, prompt=[4, 5], max_new_tokens=2),
            ]
            data_source = _FakeDataSource([samples])
            generate_rollout = make_shared_rollout_fn(
                actors,
                continuous=True,
                slot_capacity=8,
                eos_token_ids={999},
            )
            out = generate_rollout(actors[0].args, rollout_id=0, data_source=data_source)
            self.assertEqual(len(tracker.continuous_calls), 4)
            req_counts = [len(call[2]) for call in tracker.continuous_calls]
            self.assertEqual(req_counts, [1, 1, 0, 0])
            self.assertTrue(all(call[4] is True for call in tracker.continuous_calls))
            self.assertEqual(out.samples[0].status, _FakeSample.Status.COMPLETED)
            self.assertEqual(out.samples[1].status, _FakeSample.Status.TRUNCATED)

    def test_ep_rank_failure_taints_all_actors_and_blocks_subsequent_use(self):
        def _failing_generate(ctx, cfg, prompts, resp_len, seed):
            if ctx.rank == 2:
                raise RuntimeError("rank-2 CUDA failure")
            return default_generate(ctx, cfg, prompts, resp_len, seed)

        fake_mod, _tracker = make_fake_megatron_kl0(generate_fn=_failing_generate)
        with TemporaryDirectory() as tmp, stub_modules({"megatron_kl0": fake_mod}):
            actors = self._make_ep4_actors(Path(tmp))
            samples = [_FakeSample(index=i, prompt=[1, 2]) for i in range(4)]
            generate_rollout = make_shared_rollout_fn(actors, response_length=2)
            with self.assertRaisesRegex(CollectiveSyncError, "rank-2 CUDA failure"):
                generate_rollout(actors[0].args, rollout_id=0, data_source=_FakeDataSource([samples]))

            # All 4 actors are tainted and refuse further rollout or training (no auto-pass).
            for actor in actors:
                self.assertTrue(actor.get_kl0_state()["tainted"])
                with self.assertRaises(SharedGenerationError):
                    actor.generate_shared_rollout({"q": [1, 2]}, rollout_id=1, response_length=2)
                with self.assertRaisesRegex(RuntimeError, "inactive"):
                    actor.train_actor(1, {})

    def test_strict_postprocess_hook_fails_closed_on_missing_version_or_logprob_diff(self):
        hook = make_shared_rollout_postprocess_hook(strict=True)
        rollout_data = {
            "tokens": [[1, 2, 3]],
            "response_lengths": [2],
            "rollout_log_probs": [[-0.5, -0.25]],
            "log_probs": [[-0.5, -0.375]],
            "loss_masks": [[1, 1]],
            "weight_versions": [["0"]],
            "kl0_request_ids": ["q0"],
        }
        with self.assertRaisesRegex(ValueError, "missing expected training weight_version"):
            hook(SimpleNamespace(rank=0), 0, rollout_data)

        with self.assertRaisesRegex(SharedAuditError, "1/2 diffs"):
            hook(SimpleNamespace(rank=0, kl0_current_weight_version="0"), 0, rollout_data)

    def test_plan_fixed_ep_shards_handles_fewer_prompts_than_ranks(self):
        plan = plan_fixed_ep_shards(["a", "b"], [[1, 2], [3, 4]], world_size=4)
        self.assertEqual(plan.pad_to, 1)
        self.assertEqual([len(s.prompts) for s in plan.shards], [1, 1, 0, 0])
        self.assertTrue(all(s.dummy_prompt == (1, 2) for s in plan.shards))
        self.assertEqual(plan.reassemble([["A"], ["B"], [], []]), ["A", "B"])

        cplan = plan_continuous_ep_shards(["a"], [[1, 2]], [4], [7], world_size=4)
        self.assertEqual([len(s.requests) for s in cplan.shards], [1, 0, 0, 0])
        self.assertEqual(cplan.reassemble([["A"], [], [], []]), ["A"])

    def test_prompt_grouped_contiguous_ep_sharding_grpo_8g_16g_and_uneven(self):
        # 8 unique prompts x 8 GRPO samples each = 64 samples, interleaved out of group order.
        unique_prompts = [[100 + g] * (16 + g * 4) for g in range(8)]
        req_ids: list[str] = []
        prompts: list[list[int]] = []
        for sample_copy in range(8):
            for group_idx in range(8):
                req_ids.append(f"g{group_idx}-c{sample_copy}")
                prompts.append(unique_prompts[group_idx])

        # 8G EP8: each of the 8 ranks gets all 8 copies of exactly 1 unique prompt!
        plan8 = plan_fixed_ep_shards(req_ids, prompts, world_size=8)
        self.assertEqual(plan8.pad_to, 8)
        for rank, shard in enumerate(plan8.shards):
            self.assertEqual(len(shard.prompts), 8)
            self.assertEqual(set(shard.prompts), {tuple(unique_prompts[rank])})
        # Reassemble restores original interleaved order exactly.
        rank_outputs8 = [[f"out:{rid}" for rid in shard.request_ids] for shard in plan8.shards]
        self.assertEqual(plan8.reassemble(rank_outputs8), [f"out:{rid}" for rid in req_ids])

        # 16G EP16: each rank gets 4 identical copies of 1 unique prompt (rank 2*g and 2*g+1 share prompt g).
        plan16 = plan_fixed_ep_shards(req_ids, prompts, world_size=16)
        self.assertEqual(plan16.pad_to, 4)
        for rank, shard in enumerate(plan16.shards):
            self.assertEqual(len(shard.prompts), 4)
            self.assertEqual(set(shard.prompts), {tuple(unique_prompts[rank // 2])})
        rank_outputs16 = [[f"out:{rid}" for rid in shard.request_ids] for shard in plan16.shards]
        self.assertEqual(plan16.reassemble(rank_outputs16), [f"out:{rid}" for rid in req_ids])

        # Continuous sharding applies the exact same prompt-grouped contiguous allocation.
        budgets = [128 + (i % 4) * 32 for i in range(64)]
        seeds = [5000 + i for i in range(64)]
        cplan16 = plan_continuous_ep_shards(req_ids, prompts, budgets, seeds, world_size=16)
        for rank, shard in enumerate(cplan16.shards):
            self.assertEqual(len(shard.requests), 4)
            self.assertEqual({req[1] for req in shard.requests}, {tuple(unique_prompts[rank // 2])})
        c_outputs = [[f"c:{req[0]}" for req in shard.requests] for shard in cplan16.shards]
        self.assertEqual(cplan16.reassemble(c_outputs), [f"c:{rid}" for rid in req_ids])

        # Uneven non-divisible case: 10 requests across 4 ranks -> sizes [3, 3, 2, 2], pad_to=3, diff <= 1.
        uneven_prompts = [[1, 2], [3, 4], [1, 2], [5, 6], [3, 4], [1, 2], [5, 6], [7, 8], [3, 4], [7, 8]]
        uneven_ids = [f"u{i}" for i in range(10)]
        uplan = plan_fixed_ep_shards(uneven_ids, uneven_prompts, world_size=4)
        self.assertEqual(uplan.pad_to, 3)
        self.assertEqual([len(s.prompts) for s in uplan.shards], [3, 3, 2, 2])
        # First prompt [1, 2] appears 3 times -> all 3 land on rank 0; second prompt [3, 4] appears 3 times -> rank 1.
        self.assertEqual(set(uplan.shards[0].prompts), {(1, 2)})
        self.assertEqual(set(uplan.shards[1].prompts), {(3, 4)})
        self.assertEqual(set(uplan.shards[2].prompts), {(5, 6)})
        self.assertEqual(set(uplan.shards[3].prompts), {(7, 8)})
        self.assertEqual(
            uplan.reassemble([[f"v:{rid}" for rid in s.request_ids] for s in uplan.shards]),
            [f"v:{rid}" for rid in uneven_ids],
        )

        cuplan = plan_continuous_ep_shards(uneven_ids, uneven_prompts, [16] * 10, list(range(10)), world_size=4)
        self.assertEqual([len(s.requests) for s in cuplan.shards], [3, 3, 2, 2])
        self.assertEqual(
            cuplan.reassemble([[f"v:{r[0]}" for r in s.requests] for s in cuplan.shards]),
            [f"v:{rid}" for rid in uneven_ids],
        )


class TestDualEngineAuditOnlyHooks(unittest.TestCase):
    def test_audit_only_sglang_hooks_record_diffs_without_altering_training_and_export_cli_jsonl(self):
        recorder = DualEngineAuditRecorder(backend="sglang")
        sample_hook = make_rollout_sample_hook(recorder)
        postprocess_hook = make_rollout_data_postprocess_hook(recorder, strict=False)

        # Sample 0 captured via --rollout-sample-hook-path (from SGLang rollout).
        s0 = _FakeSample(index=0, prompt=[10, 11])
        s0.tokens = [10, 11, 20, 21]
        s0.response_length = 2
        s0.rollout_log_probs = [-0.5, -0.25]
        s0.weight_versions = ["7"]
        s0.loss_mask = [1, 1]
        returned = sample_hook(SimpleNamespace(), s0, rollout_id=0, evaluation=False)
        self.assertIs(returned, s0)
        self.assertEqual(s0.rollout_log_probs, [-0.5, -0.25])

        # Sample 1 captured directly from raw non-streaming SGLang response.
        recorder.record_sglang_response(
            {
                "output_ids": [30, 31],
                "meta_info": {
                    "weight_version": "7",
                    "output_token_logprobs": [[-1.0, 30, None], [-0.5, 31, None]],
                },
            },
            request_id="r0-idx1",
            prompt_tokens=[12, 13],
            rollout_id=0,
        )

        # Training-side rollout_data has 1 bit diff on sample 0 and exact match on sample 1.
        rollout_data = {
            "tokens": [[10, 11, 20, 21], [12, 13, 30, 31]],
            "response_lengths": [2, 2],
            "rollout_log_probs": [[-0.5, -0.25], [-1.0, -0.5]],
            "log_probs": [[-0.5, -0.375], [-1.0, -0.5]],
            "kl0_request_ids": ["r0-idx0", "r0-idx1"],
        }
        snapshot_before = json.dumps(rollout_data, sort_keys=True)

        # Missing explicit training_weight_version must fail closed (no auto-pass).
        with self.assertRaisesRegex(ValueError, "missing explicit training_weight_version"):
            postprocess_hook(SimpleNamespace(rank=0), 0, rollout_data)

        # Audit-only mode records diff without raising or mutating rollout_data.
        postprocess_hook(SimpleNamespace(rank=0, kl0_training_weight_version="7"), 0, rollout_data)
        self.assertEqual(json.dumps(rollout_data, sort_keys=True), snapshot_before)
        self.assertEqual(len(recorder.reports), 1)
        rep = recorder.reports[0]
        self.assertEqual(rep.to_summary_dict()["architecture"], "heterogeneous")
        self.assertEqual((rep.backend, rep.mode.value), ("sglang", "dual"))
        self.assertEqual((rep.compared_requests, rep.positions, rep.bit_diffs), (2, 4, 1))
        self.assertAlmostEqual(rep.max_abs, 0.125)
        self.assertEqual(rep.first_diff, ("r0-idx0", 1))
        self.assertFalse(rep.exact)

        # Exported JSONL is directly accepted by `slime-kl0 audit --backend sglang`.
        with TemporaryDirectory() as tmp:
            jsonl_path = recorder.write_jsonl(Path(tmp) / "dual.jsonl")
            for line in jsonl_path.read_text().splitlines():
                self.assertEqual(json.loads(line)["architecture"], "heterogeneous")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = cli_main(["audit", str(jsonl_path), "--backend", "sglang"])
            self.assertEqual(code, 0)
            cli_report = json.loads(out.getvalue())
            self.assertEqual((cli_report["positions"], cli_report["bit_diffs"], cli_report["max_abs"]), (4, 1, 0.125))

    def test_dual_engine_detects_stale_version_and_in_transit_mutation(self):
        recorder = DualEngineAuditRecorder(backend="sglang")
        s0 = _FakeSample(index=0, prompt=[1, 2])
        s0.tokens = [1, 2, 3]
        s0.response_length = 1
        s0.rollout_log_probs = [-0.5]
        s0.weight_versions = ["6"]
        recorder.record_sample(s0, rollout_id=1, request_id="q0")

        # Stale rollout version "6" vs training version "7", plus mutated rollout_log_probs in batch.
        rollout_data = {
            "tokens": [[1, 2, 3]],
            "response_lengths": [1],
            "rollout_log_probs": [[-0.9]],
            "log_probs": [[-0.5]],
            "kl0_request_ids": ["q0"],
        }
        rep = recorder.audit_training_batch(
            1,
            rollout_data,
            training_weight_version="7",
            strict=False,
        )
        self.assertEqual(rep.version_mismatches, (("q0", "6", "7"),))
        self.assertEqual(rep.in_transit_mutations, ("q0",))
        self.assertEqual(rep.compared_requests, 0)

        with self.assertRaises(DualEngineAuditError):
            recorder.audit_training_batch(
                1,
                rollout_data,
                training_weight_version="7",
                fail_on_missing=True,
            )


if __name__ == "__main__":
    unittest.main()
