"""Shared Megatron actor mixin and standard slime/Ray rollout & postprocess hooks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import importlib.util
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from ...audit import AuditResult, Trace, compare
from ...audit.distributed import synchronized_audit
from ...backends import Architecture, Backend, EngineMode
from ...backends.megatron import (
    CollectiveSyncError,
    SharedMegatronSession,
    coordinate_preflight,
    load_megatron_kl0,
)
from ...config import AuditPolicy
from .evidence import load_batch, save_batch
from .options import backend_policy
from .samples import (
    apply_trace_to_sample,
    extract_prompt_tokens,
    training_traces_from_rollout_data,
)
from .sync import RayActorCoordinator, plan_continuous_ep_shards, plan_fixed_ep_shards

logger = logging.getLogger(__name__)


class SharedAuditError(RuntimeError):
    """Raised in strict shared mode when pre-update training logprobs diverge from rollout."""


@dataclass
class FallbackRolloutFnTrainOutput:
    """Offline fallback matching ``slime.rollout.base_types.RolloutFnTrainOutput``."""

    samples: list[Any]
    metrics: dict[str, int | float] | None = None


@dataclass(frozen=True)
class RolloutAuditReport:
    """Structured pre-update audit summary for one rollout step on one actor rank."""

    rollout_id: int
    rank: int
    weight_version: str
    backend: str
    requests: int
    positions: int
    bit_diffs: int
    max_abs: float
    first_diff: tuple[str, int] | None
    per_request: dict[str, AuditResult] = field(default_factory=dict)

    @property
    def architecture(self) -> Architecture:
        return Backend(self.backend).architecture

    @property
    def mode(self) -> EngineMode:
        return Backend(self.backend).mode

    @property
    def exact(self) -> bool:
        return self.bit_diffs == 0


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def _make_rollout_fn_output(samples: list[Any], metrics: dict[str, int | float] | None = None) -> Any:
    """Construct upstream ``RolloutFnTrainOutput`` when ``slime`` is installed.

    Never swallows real import/runtime failures from an installed ``slime`` package; falls back
    only when ``slime`` is genuinely absent in a CPU-only test environment.
    """
    if _module_available("slime") or importlib.util.find_spec("slime") is not None:
        from slime.rollout.base_types import RolloutFnTrainOutput

        return RolloutFnTrainOutput(samples=samples, metrics=metrics)
    return FallbackRolloutFnTrainOutput(samples=samples, metrics=metrics)


def _trace_to_payload(trace: Trace) -> dict[str, Any]:
    return {
        "request_id": trace.request_id,
        "weight_version": trace.weight_version,
        "tokens": list(trace.tokens),
        "logprobs": list(trace.logprobs),
    }


def _trace_from_payload(payload: Mapping[str, Any]) -> Trace:
    return Trace(
        request_id=str(payload["request_id"]),
        weight_version=str(payload["weight_version"]),
        tokens=tuple(payload["tokens"]),
        logprobs=tuple(payload["logprobs"]),
    )


def _resolve_actor_rank_world(actor: Any) -> tuple[int, int, int]:
    rank = getattr(actor, "rank", None)
    if rank is None:
        rank = getattr(actor, "_rank", None)
    local_rank = getattr(actor, "local_rank", None)
    world_size = getattr(actor, "world_size", None)
    if world_size is None:
        world_size = getattr(actor, "_world_size", None)
    if (rank is None or world_size is None) and importlib.util.find_spec("torch") is not None:
        import torch.distributed as dist_mod

        if dist_mod.is_available() and dist_mod.is_initialized():
            rank = dist_mod.get_rank() if rank is None else rank
            world_size = dist_mod.get_world_size() if world_size is None else world_size
    args = getattr(actor, "args", None)
    if rank is None:
        rank = int(getattr(args, "rank", 0) or 0)
    if world_size is None:
        args_world = getattr(args, "world_size", None)
        if args_world is not None:
            world_size = int(args_world)
        else:
            nodes = int(getattr(args, "actor_num_nodes", 1) or 1)
            per_node = int(getattr(args, "actor_num_gpus_per_node", 1) or 1)
            world_size = max(1, nodes * per_node)
    if local_rank is None:
        args_local_rank = getattr(args, "local_rank", None)
        if args_local_rank is not None:
            local_rank = int(args_local_rank)
        else:
            env_local_rank = os.environ.get("LOCAL_RANK")
            if env_local_rank is not None and env_local_rank.strip().isdigit():
                local_rank = int(env_local_rank.strip())
            else:
                gpus_per_node = (
                    getattr(args, "actor_num_gpus_per_node", None)
                    or getattr(args, "num_gpus_per_node", None)
                )
                if gpus_per_node is not None and int(gpus_per_node) > 0:
                    local_rank = int(rank) % int(gpus_per_node)
                else:
                    local_rank = int(rank)
    return int(rank), int(local_rank), int(world_size)


def _reject_unsupported_actor_modes(args: Any) -> None:
    if getattr(args, "offload_train", False):
        raise NotImplementedError("shared Megatron KL0 does not support --offload-train")
    if getattr(args, "offload_rollout", False):
        raise NotImplementedError("shared Megatron KL0 does not support --offload-rollout")
    if getattr(args, "release_train", False):
        raise NotImplementedError("shared Megatron KL0 does not support --release-train")
    if getattr(args, "eval_interval", None) is not None:
        raise NotImplementedError("shared Megatron KL0 does not support --eval-interval")


def _fixed_rank_seed(seed_base: int, rollout_id: int, rank: int, world_size: int, pad_to: int) -> int:
    """Collision-free seed base for fixed-length rollout (safe for ``rollout_sequential`` ``seed_base + b``)."""
    rank_stride = max(int(pad_to), 65_536)
    rollout_stride = max(int(world_size) * rank_stride, 1_048_576)
    return int(seed_base) + int(rollout_id) * rollout_stride + int(rank) * rank_stride


def _flatten_preserving_groups(raw_samples: Sequence[Any]) -> tuple[list[Any], bool]:
    """Return flat sample references without mutating the original group container."""
    flat: list[Any] = []
    grouped = False
    for entry in raw_samples:
        if isinstance(entry, list):
            grouped = True
            flat.extend(entry)
        else:
            flat.append(entry)
    return flat, grouped


def build_runtime_context_from_actor(
    actor: Any,
    *,
    run_dir: str | Path | None = None,
    sm_module: Any = None,
    data_iterator_cls: Any = None,
    get_tokenizer_fn: Callable[[], Any] | None = None,
) -> Any:
    """Wrap an already-initialized ``MegatronTrainRayActor`` into ``RuntimeContext``.

    Reuses the actor's existing ``self.model[0]``, ``self.optimizer``, ``self.opt_param_scheduler``,
    and process groups without initializing a second model or distributed group.
    """
    RuntimeContext = load_megatron_kl0().RuntimeContext

    models = getattr(actor, "model", None)
    if isinstance(models, (list, tuple)):
        if len(models) != 1:
            raise ValueError(f"shared KL0 requires a single Megatron model chunk, got {len(models)}")
        model_list = list(models)
        model = models[0]
    elif models is not None:
        model_list = [models]
        model = models
    else:
        raise ValueError("actor has no initialized Megatron model")

    rank, local_rank, world_size = _resolve_actor_rank_world(actor)
    args = actor.args
    resolved_dir = Path(
        run_dir
        if run_dir is not None
        else getattr(args, "kl0_run_dir", None)
        or getattr(args, "save", None)
        or f"/tmp/slime_kl0_actor_{rank}"
    )

    slime_installed = _module_available("slime") or importlib.util.find_spec("slime") is not None
    sm = sm_module
    if sm is None and slime_installed:
        from slime.backends.megatron_utils import model as slime_model_mod

        sm = slime_model_mod

    iter_cls = data_iterator_cls
    if iter_cls is None and slime_installed:
        from slime.backends.megatron_utils.data import DataIterator

        iter_cls = DataIterator

    tok_fn = get_tokenizer_fn or (lambda: getattr(actor, "tokenizer", None))

    return RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        run_dir=resolved_dir,
        args=args,
        models=model_list,
        model=model,
        optimizer=getattr(actor, "optimizer", None),
        scheduler=getattr(actor, "opt_param_scheduler", None),
        model_config=getattr(model, "config", None),
        sm=sm,
        data_iterator_cls=iter_cls,
        get_tokenizer=tok_fn,
        dsa_bwd_calls=[],
        dsa_bwd_kernel=None,
        _hash_stage=None,
    )


def audit_shared_rollout_data(
    rollout_data: Mapping[str, Any],
    *,
    rollout_id: int,
    rank: int,
    weight_version: str | int,
    strict: bool = True,
    backend: str = Backend.MEGATRON.value,
    trace_dir: str | Path | None = None,
) -> RolloutAuditReport:
    """Compare original rollout logprobs against pre-update trainer logprobs in ``rollout_data``.

    When ``trace_dir`` is configured, ALWAYS calls ``evidence.load_batch`` to restore and
    cross-verify original rollout tokens, logprobs, request IDs, and policy versions against
    immutable evidence on disk—even when ``rollout_data`` already carries ``weight_versions``.
    When ``trace_dir`` is omitted (unit tests passing ``weight_versions`` directly), fails
    closed if ``weight_versions`` is missing.
    """
    if Backend(backend) is not Backend.MEGATRON:
        raise ValueError("the shared actor requires the megatron backend")
    data = rollout_data
    if trace_dir is not None:
        if not str(trace_dir).strip():
            raise ValueError("missing shared trace directory")
        data = load_batch(trace_dir, int(rollout_id), data)
    elif data.get("weight_versions") is None:
        raise ValueError(
            f"rank {rank} rollout_data missing weight_versions and kl0_trace_dir is not configured"
        )

    pairs = training_traces_from_rollout_data(
        data,
        weight_version=weight_version,
        rank=rank,
        rollout_id=rollout_id,
    )
    positions = 0
    bit_diffs = 0
    max_abs = 0.0
    first_diff: tuple[str, int] | None = None
    per_request: dict[str, AuditResult] = {}
    for rollout_trace, train_trace in pairs:
        res = compare(rollout_trace, train_trace)
        per_request[rollout_trace.request_id] = res
        positions += res.positions
        bit_diffs += res.bit_diffs
        max_abs = max(max_abs, res.max_abs)
        if first_diff is None and res.first_diff is not None:
            first_diff = (rollout_trace.request_id, res.first_diff)
    report = RolloutAuditReport(
        rollout_id=int(rollout_id),
        rank=int(rank),
        weight_version=str(weight_version),
        backend=backend,
        requests=len(pairs),
        positions=positions,
        bit_diffs=bit_diffs,
        max_abs=max_abs,
        first_diff=first_diff,
        per_request=per_request,
    )
    if strict and not report.exact:
        raise SharedAuditError(
            f"shared Megatron KL0 mismatch at rollout_id={rollout_id} rank={rank} "
            f"version={weight_version}: {bit_diffs}/{positions} diffs (max_abs={max_abs}, first={first_diff})"
        )
    return report


def make_shared_rollout_postprocess_hook(
    sink: list[RolloutAuditReport] | Callable[[RolloutAuditReport], None] | None = None,
    *,
    strict: bool = True,
    rank_getter: Callable[[], int] | None = None,
    version_getter: Callable[[int, Mapping[str, Any]], str] | None = None,
    trace_dir: str | Path | None = None,
) -> Callable[[Any, int, Mapping[str, Any]], None]:
    """Build a standard slime ``--rollout-data-postprocess-path`` hook for shared KL0 audits.

    Runs inside ``MegatronTrainRayActor.train_actor`` after ``compute_log_prob`` and before
    ``train(...)`` mutates weights. Fails closed if the expected policy version or evidence is
    unavailable.
    """

    def postprocess(args: Any, rollout_id: int, rollout_data: Mapping[str, Any]) -> None:
        rank = rank_getter() if rank_getter is not None else int(getattr(args, "rank", 0) or 0)
        if version_getter is not None:
            version = version_getter(rollout_id, rollout_data)
        else:
            explicit = getattr(args, "kl0_current_weight_version", None)
            if explicit is None:
                raise ValueError("missing expected training weight_version for shared KL0 audit")
            version = str(explicit)
        resolved_trace_dir = trace_dir if trace_dir is not None else getattr(args, "kl0_trace_dir", None)
        report = audit_shared_rollout_data(
            rollout_data,
            rollout_id=rollout_id,
            rank=rank,
            weight_version=version,
            strict=strict,
            trace_dir=resolved_trace_dir,
        )
        if isinstance(sink, list):
            sink.append(report)
        elif callable(sink):
            sink(report)

    return postprocess


class SharedMegatronActorMixin:
    """Mixin extending ``MegatronTrainRayActor`` with shared-instance KL0 rollout & versioning.

    Compose with upstream ``MegatronTrainRayActor`` via ``create_shared_megatron_actor_cls()``
    and pass the class to ``slime.ray.placement_group.create_training_models(..., actor_cls=...)``.
    """

    def _build_kl0_config(self, args: Any) -> Any:
        cfg = getattr(args, "kl0_config", None)
        if cfg is None:
            cfg = load_megatron_kl0().KL0Config.from_env()
        for field_name in ("moe_dispatcher", "moe_expert_gemm"):
            expected = getattr(args, "kl0_" + field_name, None)
            actual = getattr(cfg, field_name, None)
            if expected is not None and actual != expected:
                raise ValueError(
                    f"Shared actor {field_name}={actual!r} disagrees with driver {expected!r}. "
                    "Propagate megatron_actor_runtime_env() to every training actor."
                )
        return cfg

    def _build_kl0_runtime_context(self) -> Any:
        return build_runtime_context_from_actor(self)

    def _init_shared_kl0(self, args: Any, *, initial_weight_version: str | int) -> None:
        cfg = self._build_kl0_config(args)
        ctx = self._build_kl0_runtime_context()
        collective_min_max = getattr(self, "_kl0_collective_min_max", None)
        session = SharedMegatronSession(
            ctx,
            cfg,
            initial_weight_version=initial_weight_version,
            collective_min_max=collective_min_max,
        )
        session.open()
        self._kl0_ctx = ctx
        self._kl0_config = cfg
        self._kl0_session = session
        self._kl0_pending_version_bump = False
        self._kl0_audit_reports: list[RolloutAuditReport] = []
        self._kl0_last_trained_rollout_id: int | None = None

    def init(
        self,
        args: Any,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
        if role == "actor" and not getattr(args, "debug_rollout_only", False):
            _reject_unsupported_actor_modes(args)
            self._kl0_policy = backend_policy(args, Backend.MEGATRON)
            # In reuse mode, bind fingerprinted cache dirs before super().init() so model/Megatron
            # imports reuse the same caches. In isolated mode, defer until install_kl0() after
            # torch.distributed is initialized so rank 0 validates/creates and broadcasts one shared dir.
            if os.environ.get("MEGATRON_KL0_CACHE_MODE", "reuse").strip().lower() != "isolated":
                try:
                    mkl0 = load_megatron_kl0()
                    cfg_caches = getattr(mkl0, "configure_kl0_caches", None)
                    if callable(cfg_caches):
                        cfg_caches(args=args, config=self._build_kl0_config(args))
                except Exception:
                    # Non-fatal before super().init(); install_kl0() validates caches strictly later.
                    pass
        start_rollout_id = super().init(args, role, with_ref, with_opd_teacher)
        self._kl0_session = None
        self._kl0_audit_reports = []
        if role == "actor" and not getattr(args, "debug_rollout_only", False):
            init_ver = getattr(args, "update_weight_start_version", None)
            if init_ver is None:
                if start_rollout_id is None:
                    raise ValueError("cannot initialize shared KL0 actor without an initial weight version")
                init_ver = start_rollout_id
            self._init_shared_kl0(args, initial_weight_version=str(init_ver))
            user_postprocess = getattr(self, "rollout_data_postprocess", None)
            if getattr(args, "kl0_enable_train_audit", True):
                audit_hook = make_shared_rollout_postprocess_hook(
                    self._kl0_audit_reports,
                    strict=self._kl0_policy is AuditPolicy.STRICT,
                    rank_getter=lambda: self._kl0_ctx.rank,
                    version_getter=lambda _rid, _data: str(self._kl0_session.weight_version),
                    trace_dir=getattr(args, "kl0_trace_dir", None),
                )

                @synchronized_audit
                def _chained_postprocess(hook_args: Any, rollout_id: int, rollout_data: Any) -> None:
                    if user_postprocess is not None:
                        user_postprocess(hook_args, rollout_id, rollout_data)
                    audit_hook(hook_args, rollout_id, rollout_data)

                self.rollout_data_postprocess = _chained_postprocess
        return start_rollout_id

    @property
    def kl0_weight_version(self) -> str:
        session = getattr(self, "_kl0_session", None)
        if session is None or session.weight_version is None:
            raise RuntimeError("shared KL0 session is not initialized")
        return session.weight_version

    def generate_shared_rollout(
        self,
        prompts: Mapping[str, Sequence[int]] | Sequence[tuple[str, Sequence[int], int, int]],
        *,
        rollout_id: int,
        response_length: int | None = None,
        seed: int = 0,
        continuous: bool = False,
        slot_capacity: int = 16,
        eos_token_ids: Sequence[int] | set[int] | frozenset[int] = (),
        pad_to: int | None = None,
        dummy_prompt: Sequence[int] | None = None,
        expected_weight_version: str | None = None,
    ) -> dict[str, Any]:
        """Generate responses on the actor's live Megatron model in lockstep across EP ranks.

        All local state/version checks are folded into ``sync_preflight=True`` so a single rank
        never raises before entering the collective pre-flight barrier and deadlocking peers.
        """
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None:
            raise RuntimeError("shared KL0 session is not initialized")

        local_err: Exception | None = None
        if self._kl0_pending_version_bump:
            local_err = CollectiveSyncError(
                f"actor rank {self._kl0_ctx.rank} completed training without advancing weight_version via update_weights()"
            )
        elif expected_weight_version is not None and session.weight_version != str(expected_weight_version):
            local_err = CollectiveSyncError(
                f"actor rank {self._kl0_ctx.rank} weight_version {session.weight_version!r} "
                f"!= expected {expected_weight_version!r}"
            )

        if continuous:
            traces, stop_reasons, metrics = session.generate_continuous(
                prompts,  # type: ignore[arg-type]
                weight_version=session.weight_version,
                slot_capacity=slot_capacity,
                eos_token_ids=eos_token_ids,
                sync_preflight=True,
                preflight_error=local_err,
            )
            metrics_dict = (
                {k: getattr(metrics, k) for k in getattr(metrics, "__dataclass_fields__", {})}
                if metrics is not None
                else {}
            )
            return {
                "rank": self._kl0_ctx.rank,
                "rollout_id": int(rollout_id),
                "weight_version": session.weight_version,
                "model_id": session.model_id,
                "traces": [_trace_to_payload(t) for t in traces],
                "stop_reasons": list(stop_reasons),
                "metrics": metrics_dict,
            }

        if response_length is None and local_err is None:
            local_err = ValueError("fixed-length shared rollout requires response_length")
        traces = session.generate(
            prompts,  # type: ignore[arg-type]
            weight_version=session.weight_version,
            response_length=response_length if response_length is not None else 0,
            seed=seed,
            pad_to=pad_to,
            dummy_prompt=dummy_prompt,
            sync_preflight=True,
            preflight_error=local_err,
        )
        return {
            "rank": self._kl0_ctx.rank,
            "rollout_id": int(rollout_id),
            "weight_version": session.weight_version,
            "model_id": session.model_id,
            "traces": [_trace_to_payload(t) for t in traces],
            "stop_reasons": ["max_tokens"] * len(traces),
            "metrics": {},
        }

    def train_actor(self, rollout_id: int, rollout_data: Any, external_data: Any = None) -> None:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None and not session.is_active:
            raise RuntimeError(f"cannot train actor while shared KL0 session is inactive (tainted={session.tainted})")
        try:
            super().train_actor(rollout_id, rollout_data, external_data=external_data)
        except Exception as exc:
            if session is not None:
                session.mark_tainted(f"training failure: {exc}")
            raise
        if session is not None:
            self._kl0_pending_version_bump = True
            self._kl0_last_trained_rollout_id = int(rollout_id)

    def update_weights(self) -> str | None:
        """Advance shared policy version after an in-place optimizer step without external refit.

        Coordinates all EP ranks on ``(is_active, current_version, pending_version_bump)`` BEFORE
        mutating any rank's bound version so partial rank failure never leaves versions skewed.
        """
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None:
            return super().update_weights()

        current_version = str(session.weight_version) if session.weight_version is not None else ""
        pending_flag = 1 if self._kl0_pending_version_bump else 0
        coordinate_preflight(
            local_ok=session.is_active and bool(current_version),
            weight_version=current_version,
            response_length=1,
            step_shape=1,
            backend=self._kl0_config.rollout_backend,
            mode="fixed",
            extra_state=pending_flag,
            collective_min_max=getattr(self, "_kl0_collective_min_max", None),
        )

        if self._kl0_pending_version_bump:
            next_version = session.advance_weight_version()
            self._kl0_pending_version_bump = False
        else:
            next_version = current_version
        return next_version

    def sleep(self) -> None:
        raise NotImplementedError("shared Megatron KL0 does not support offload_train sleep()")

    def wake_up(self) -> None:
        raise NotImplementedError("shared Megatron KL0 does not support offload_train wake_up()")

    def mark_kl0_tainted(self, reason: str) -> None:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None:
            session.mark_tainted(reason)

    def get_kl0_state(self) -> dict[str, Any]:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None:
            return {"active": False}
        report = session.install_report or {}
        moe_evidence: dict[str, Any] = {
            "moe_dispatcher": report.get("moe_dispatcher", getattr(self._kl0_config, "moe_dispatcher", None)),
            "moe_expert_gemm": report.get("moe_expert_gemm", getattr(self._kl0_config, "moe_expert_gemm", None)),
            "moe_expert_gemm_backward": report.get("moe_expert_gemm_backward", "te"),
        }
        for key in (
            "moe_dispatcher_verified",
            "moe_expert_gemm_layers",
            "deepgemm_jit_cache",
            "moe_backend_evidence_dir",
            "kl0_cache",
            "precompile_stats",
        ):
            if key in report:
                moe_evidence[key] = report[key]
        return {
            "rank": self._kl0_ctx.rank,
            "architecture": Backend.MEGATRON.architecture.value,
            "mode": Backend.MEGATRON.mode.value,
            "active": session.is_active,
            "tainted": session.tainted,
            "taint_reason": session.taint_reason,
            "weight_version": session.weight_version,
            "update_count": session.update_count,
            "model_id": session.model_id,
            "last_trained_rollout_id": self._kl0_last_trained_rollout_id,
            "moe_backend": moe_evidence,
            "audit_reports": list(self._kl0_audit_reports),
        }

    def close_kl0(self) -> None:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None:
            session.close()


def create_shared_megatron_actor_cls(base_cls: type | None = None) -> type:
    """Create a ``MegatronTrainRayActor`` subclass with ``SharedMegatronActorMixin``."""
    if base_cls is None:
        from slime.backends.megatron_utils.actor import MegatronTrainRayActor

        base_cls = MegatronTrainRayActor

    class SharedMegatronTrainRayActor(SharedMegatronActorMixin, base_cls):
        """Slime MegatronTrainRayActor extended with in-place strict-KL0 rollout."""

    SharedMegatronTrainRayActor.__name__ = f"KL0{base_cls.__name__}"
    return SharedMegatronTrainRayActor


def make_shared_rollout_fn(
    actors: Sequence[Any],
    *,
    response_length: int | None = None,
    continuous: bool = False,
    slot_capacity: int = 16,
    eos_token_ids: Sequence[int] | set[int] | frozenset[int] = (),
    seed_base: int = 0,
    tokenizer: Any = None,
    reward_fn: Callable[[Any, Any], float] | None = None,
    trace_dir: str | Path | None = None,
    remote_caller: Callable[
        [Sequence[Any], str, Sequence[tuple[Any, ...]], Sequence[Mapping[str, Any]]],
        list[Any],
    ]
    | None = None,
    taint_on_failure: bool = True,
) -> Callable[..., Any]:
    """Build a shared-actor rollout callable compatible with ``call_rollout_fn``.

    For upstream slime's ``--rollout-function-path`` (which only imports top-level functions in
    the separate ``RolloutManager`` process), use
    ``slime_kl0.integrations.slime.entrypoint.generate_shared_rollout``.
    """
    coordinator = RayActorCoordinator(actors, remote_caller=remote_caller)

    def _abort_actors(exc: Exception) -> None:
        if not taint_on_failure:
            return
        try:
            coordinator.call_all(
                "mark_kl0_tainted",
                per_rank_args=[(f"driver abort: {exc}",)] * coordinator.world_size,
            )
        except Exception as abort_exc:
            logger.warning("Failed to taint shared KL0 actors after rollout failure: %s", abort_exc)

    def generate_rollout(
        args: Any,
        rollout_id: int,
        data_source: Any,
        evaluation: bool = False,
    ) -> Any:
        if evaluation:
            raise NotImplementedError("shared Megatron KL0 does not support evaluation rollouts")

        t_fn0 = time.perf_counter()
        batch_size = int(getattr(args, "rollout_batch_size", 1))
        raw_samples = list(data_source.get_samples(batch_size))
        samples, _grouped = _flatten_preserving_groups(raw_samples)
        if not samples:
            raise ValueError("data_source returned no samples for shared rollout")

        resp_len = (
            response_length
            if response_length is not None
            else int(getattr(args, "rollout_max_response_len", 16))
        )
        resolved_trace_dir = trace_dir if trace_dir is not None else getattr(args, "kl0_trace_dir", None)
        request_ids: list[str] = []
        seen_indices: set[int] = set()
        for i, sample in enumerate(samples):
            idx = getattr(sample, "index", None)
            if resolved_trace_dir is not None:
                if type(idx) is not int or idx < 0:
                    raise ValueError("shared trace evidence requires non-negative integer sample.index")
                if idx in seen_indices:
                    raise ValueError(f"duplicate sample.index {idx} in rollout {rollout_id}")
                seen_indices.add(idx)
                request_ids.append(f"r{int(rollout_id)}-idx{idx}")
            else:
                request_ids.append(f"r{int(rollout_id)}-idx{idx}" if idx is not None else f"r{int(rollout_id)}-s{i}")
        if len(set(request_ids)) != len(request_ids):
            request_ids = [f"r{int(rollout_id)}-s{i}-{rid}" for i, rid in enumerate(request_ids)]

        # Deduplicate text-prompt tokenization across identical prompts (e.g. GRPO n_samples_per_prompt).
        encoded_prompt_cache: dict[str, tuple[int, ...]] = {}
        prompts: list[tuple[int, ...]] = []
        for sample in samples:
            raw_tokens = getattr(sample, "tokens", None)
            raw_prompt = getattr(sample, "prompt", None)
            if (raw_tokens is None or len(raw_tokens) == 0) and isinstance(raw_prompt, str) and raw_prompt:
                cached = encoded_prompt_cache.get(raw_prompt)
                if cached is None:
                    cached = extract_prompt_tokens(sample, tokenizer=tokenizer)
                    encoded_prompt_cache[raw_prompt] = cached
                prompts.append(cached)
            else:
                prompts.append(extract_prompt_tokens(sample, tokenizer=tokenizer))

        t_rpc0 = time.perf_counter()
        if continuous:
            make_request_seed = load_megatron_kl0().make_request_seed

            budgets = [int(getattr(s, "max_new_tokens", None) or resp_len) for s in samples]
            seeds = [make_request_seed(seed_base, int(rollout_id), idx) for idx in range(len(samples))]
            plan = plan_continuous_ep_shards(
                request_ids,
                prompts,
                budgets,
                seeds,
                world_size=coordinator.world_size,
            )
            per_rank_args = [(shard.requests,) for shard in plan.shards]
            per_rank_kwargs = [
                dict(
                    rollout_id=int(rollout_id),
                    continuous=True,
                    slot_capacity=slot_capacity,
                    eos_token_ids=eos_token_ids,
                )
                for _ in plan.shards
            ]
            rank_payloads = coordinator.call_all(
                "generate_shared_rollout",
                per_rank_args=per_rank_args,
                per_rank_kwargs=per_rank_kwargs,
                on_failure=_abort_actors,
            )
        else:
            plan = plan_fixed_ep_shards(
                request_ids,
                prompts,
                world_size=coordinator.world_size,
            )
            per_rank_args = [
                (dict(zip(shard.request_ids, shard.prompts, strict=True)),)
                for shard in plan.shards
            ]
            per_rank_kwargs = [
                dict(
                    rollout_id=int(rollout_id),
                    response_length=resp_len,
                    seed=_fixed_rank_seed(
                        seed_base,
                        int(rollout_id),
                        shard.rank,
                        coordinator.world_size,
                        shard.pad_to,
                    ),
                    continuous=False,
                    pad_to=shard.pad_to,
                    dummy_prompt=shard.dummy_prompt,
                )
                for shard in plan.shards
            ]
            rank_payloads = coordinator.call_all(
                "generate_shared_rollout",
                per_rank_args=per_rank_args,
                per_rank_kwargs=per_rank_kwargs,
                on_failure=_abort_actors,
            )
        actor_rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0

        t_post0 = time.perf_counter()
        weight_version = coordinator.verify_uniform_version(rank_payloads)
        per_rank_pairs = [
            list(
                zip(
                    [_trace_from_payload(t) for t in payload["traces"]],
                    payload.get("stop_reasons", ["max_tokens"] * len(payload["traces"])),
                    strict=True,
                )
            )
            for payload in rank_payloads
        ]
        ordered_pairs = plan.reassemble(per_rank_pairs)

        for index, (trace, _) in enumerate(ordered_pairs):
            if trace.request_id != request_ids[index] or trace.weight_version != weight_version:
                raise CollectiveSyncError("actor returned a different request ID or weight version")
            prompt = prompts[index]
            if trace.tokens[:-len(trace.logprobs)] != prompt:
                raise CollectiveSyncError("actor returned a different prompt")

        decoded_responses: list[str] | None = None
        if tokenizer is not None:
            batch_decode = getattr(tokenizer, "batch_decode", None)
            if callable(batch_decode):
                resp_token_lists = [list(trace.tokens[-len(trace.logprobs) :]) for trace, _ in ordered_pairs]
                decoded = list(batch_decode(resp_token_lists, skip_special_tokens=False))
                if len(decoded) != len(ordered_pairs):
                    raise RuntimeError(
                        f"tokenizer.batch_decode returned {len(decoded)} responses for {len(ordered_pairs)} samples"
                    )
                decoded_responses = decoded

        for idx, (sample, (trace, stop_reason)) in enumerate(zip(samples, ordered_pairs, strict=True)):
            apply_trace_to_sample(
                sample,
                trace,
                rollout_id=int(rollout_id),
                tokenizer=None if decoded_responses is not None else tokenizer,
                decoded_response=decoded_responses[idx] if decoded_responses is not None else None,
                stop_reason=stop_reason,
            )

        evidence_save_ms = 0.0
        if resolved_trace_dir is not None:
            t_ev0 = time.perf_counter()
            save_batch(resolved_trace_dir, int(rollout_id), samples)
            evidence_save_ms = (time.perf_counter() - t_ev0) * 1000.0

        if reward_fn is not None:
            for sample in samples:
                sample.reward = reward_fn(args, sample)

        t_end = time.perf_counter()
        driver_post_ms = (t_end - t_post0) * 1000.0
        rollout_fn_ms = (t_end - t_fn0) * 1000.0

        metrics: dict[str, int | float] = {
            "kl0/num_samples": int(len(samples)),
            "kl0/world_size": int(coordinator.world_size),
            "kl0/continuous": 1 if continuous else 0,
            "kl0/actor_rpc_ms": float(actor_rpc_ms),
            "kl0/evidence_save_ms": float(evidence_save_ms),
            "kl0/driver_post_ms": float(driver_post_ms),
            "kl0/rollout_fn_ms": float(rollout_fn_ms),
        }
        if weight_version.isdigit():
            metrics["kl0/weight_version"] = int(weight_version)
        return _make_rollout_fn_output(samples=raw_samples, metrics=metrics)

    return generate_rollout


__all__ = [
    "RolloutAuditReport",
    "SharedAuditError",
    "SharedMegatronActorMixin",
    "audit_shared_rollout_data",
    "build_runtime_context_from_actor",
    "create_shared_megatron_actor_cls",
    "make_shared_rollout_fn",
    "make_shared_rollout_postprocess_hook",
]
