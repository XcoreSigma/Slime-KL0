"""Shared Megatron actor mixin and standard slime/Ray rollout & postprocess hooks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...audit import AuditResult, Trace, compare
from ...backends.shared import CollectiveSyncError, SharedMegatronSession, coordinate_preflight
from .samples import (
    apply_trace_to_sample,
    extract_prompt_tokens,
    training_traces_from_rollout_data,
)
from .sync import RayActorCoordinator, plan_continuous_ep_shards, plan_fixed_ep_shards


class SharedAuditError(RuntimeError):
    """Raised in strict shared mode when pre-update training logprobs diverge from rollout."""


@dataclass
class FallbackRolloutFnTrainOutput:
    """Offline fallback matching ``slime.rollout.base_types.RolloutFnTrainOutput``."""

    samples: list[Any]
    metrics: dict[str, Any] | None = None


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
    def exact(self) -> bool:
        return self.bit_diffs == 0


def _make_rollout_fn_output(samples: list[Any], metrics: dict[str, Any] | None = None) -> Any:
    try:
        from slime.rollout.base_types import RolloutFnTrainOutput

        return RolloutFnTrainOutput(samples=samples, metrics=metrics)
    except Exception:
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
    local_rank = getattr(actor, "local_rank", None)
    world_size = getattr(actor, "world_size", None)
    if rank is None or world_size is None:
        try:
            import torch.distributed as dist_mod

            if dist_mod.is_available() and dist_mod.is_initialized():
                rank = dist_mod.get_rank() if rank is None else rank
                world_size = dist_mod.get_world_size() if world_size is None else world_size
        except Exception:
            pass
    args = getattr(actor, "args", None)
    if rank is None:
        rank = int(getattr(args, "rank", 0) or 0)
    if local_rank is None:
        local_rank = int(getattr(args, "local_rank", rank) or 0)
    if world_size is None:
        world_size = int(getattr(args, "world_size", 1) or 1)
    return int(rank), int(local_rank), int(world_size)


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
    from slime_kl0.megatron.integrations.megatron import RuntimeContext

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

    sm = sm_module
    if sm is None:
        try:
            from slime.backends.megatron_utils import model as slime_model_mod

            sm = slime_model_mod
        except Exception:
            sm = None

    iter_cls = data_iterator_cls
    if iter_cls is None:
        try:
            from slime.backends.megatron_utils.data import DataIterator

            iter_cls = DataIterator
        except Exception:
            iter_cls = None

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
    backend: str = "shared_megatron",
) -> RolloutAuditReport:
    """Compare original rollout logprobs against pre-update trainer logprobs in ``rollout_data``."""
    pairs = training_traces_from_rollout_data(
        rollout_data,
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
) -> Callable[[Any, int, Mapping[str, Any]], None]:
    """Build a standard slime ``--rollout-data-postprocess-path`` hook for shared KL0 audits.

    Runs inside ``MegatronTrainRayActor.train_actor`` after ``compute_log_prob`` and before
    ``train(...)`` mutates weights. Fails closed if the expected policy version is unavailable.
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
        report = audit_shared_rollout_data(
            rollout_data,
            rollout_id=rollout_id,
            rank=rank,
            weight_version=version,
            strict=strict,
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
        from slime_kl0.megatron import KL0Config

        cfg = getattr(args, "kl0_config", None)
        if cfg is not None:
            return cfg
        return KL0Config.from_env()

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
        self._kl0_strict_audit = bool(getattr(args, "kl0_strict_audit", True))
        self._kl0_shared_mode = bool(getattr(args, "kl0_shared_mode", True))
        self._kl0_last_trained_rollout_id: int | None = None

    def init(
        self,
        args: Any,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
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
                    strict=self._kl0_strict_audit,
                    rank_getter=lambda: self._kl0_ctx.rank,
                    version_getter=lambda _rid, _data: str(self._kl0_session.weight_version),
                )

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

        Always runs collective pre-flight before entering GPU collectives and refuses to generate
        after a training step until ``update_weights()`` has advanced ``weight_version``.
        """
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None:
            raise RuntimeError("shared KL0 session is not initialized")
        if self._kl0_pending_version_bump:
            raise CollectiveSyncError(
                f"actor rank {self._kl0_ctx.rank} completed training without advancing weight_version via update_weights()"
            )
        if expected_weight_version is not None and session.weight_version != str(expected_weight_version):
            raise CollectiveSyncError(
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

        if response_length is None:
            raise ValueError("fixed-length shared rollout requires response_length")
        traces = session.generate(
            prompts,  # type: ignore[arg-type]
            weight_version=session.weight_version,
            response_length=response_length,
            seed=seed,
            pad_to=pad_to,
            dummy_prompt=dummy_prompt,
            sync_preflight=True,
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
        super().train_actor(rollout_id, rollout_data, external_data=external_data)
        if session is not None:
            self._kl0_pending_version_bump = True
            self._kl0_last_trained_rollout_id = int(rollout_id)

    def update_weights(self) -> str | None:
        """Advance shared policy version after an in-place optimizer step without external refit."""
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None or not getattr(self, "_kl0_shared_mode", False):
            return super().update_weights()

        if self._kl0_pending_version_bump:
            next_version = session.advance_weight_version()
            self._kl0_pending_version_bump = False
        else:
            next_version = str(session.weight_version)

        coordinate_preflight(
            local_ok=session.is_active,
            weight_version=next_version,
            response_length=1,
            step_shape=1,
            backend=self._kl0_config.rollout_backend,
            mode="fixed",
            collective_min_max=getattr(self, "_kl0_collective_min_max", None),
        )
        return next_version

    def sleep(self) -> None:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None:
            session.on_world_reset(destroy=False)
        super().sleep()

    def wake_up(self) -> None:
        super().wake_up()
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None:
            session.on_world_reset(destroy=False)

    def mark_kl0_tainted(self, reason: str) -> None:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is not None:
            session.mark_tainted(reason)

    def get_kl0_state(self) -> dict[str, Any]:
        session: SharedMegatronSession | None = getattr(self, "_kl0_session", None)
        if session is None:
            return {"active": False}
        return {
            "rank": self._kl0_ctx.rank,
            "active": session.is_active,
            "tainted": session.tainted,
            "taint_reason": session.taint_reason,
            "weight_version": session.weight_version,
            "update_count": session.update_count,
            "model_id": session.model_id,
            "last_trained_rollout_id": self._kl0_last_trained_rollout_id,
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
    remote_caller: Callable[
        [Sequence[Any], str, Sequence[tuple[Any, ...]], Sequence[Mapping[str, Any]]],
        list[Any],
    ]
    | None = None,
    taint_on_failure: bool = True,
) -> Callable[..., Any]:
    """Build a standard slime ``--rollout-function-path`` generator backed by shared actors.

    Signature matches ``slime.rollout.base_types.call_rollout_fn``:
    ``generate_rollout(args, rollout_id, data_source, evaluation=False) -> RolloutFnTrainOutput``.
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
        except Exception:
            pass

    def generate_rollout(
        args: Any,
        rollout_id: int,
        data_source: Any,
        evaluation: bool = False,
    ) -> Any:
        batch_size = int(
            getattr(args, "eval_batch_size", None)
            if evaluation and getattr(args, "eval_batch_size", None) is not None
            else getattr(args, "rollout_batch_size", 1)
        )
        raw_samples = data_source.get_samples(batch_size)
        samples: list[Any] = []
        for entry in raw_samples:
            if isinstance(entry, list):
                samples.extend(entry)
            else:
                samples.append(entry)
        if not samples:
            raise ValueError("data_source returned no samples for shared rollout")

        resp_len = (
            response_length
            if response_length is not None
            else int(getattr(args, "rollout_max_response_len", 16))
        )
        request_ids = [
            str(getattr(s, "index", None) if getattr(s, "index", None) is not None else f"r{rollout_id}-s{i}")
            for i, s in enumerate(samples)
        ]
        if len(set(request_ids)) != len(request_ids):
            request_ids = [f"r{rollout_id}-s{i}-{rid}" for i, rid in enumerate(request_ids)]

        prompts = [extract_prompt_tokens(s, tokenizer=tokenizer) for s in samples]

        if continuous:
            from slime_kl0.megatron.rollout.continuous import make_request_seed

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
                    seed=seed_base + int(rollout_id) * 1_048_576 + shard.rank * 4096,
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

        for sample, (trace, stop_reason) in zip(samples, ordered_pairs, strict=True):
            apply_trace_to_sample(
                sample,
                trace,
                rollout_id=int(rollout_id),
                tokenizer=tokenizer,
                stop_reason=stop_reason,
                backend="shared_megatron",
            )
            if reward_fn is not None:
                sample.reward = reward_fn(args, sample)

        metrics = {
            "kl0/weight_version": weight_version,
            "kl0/num_samples": len(samples),
            "kl0/world_size": coordinator.world_size,
            "kl0/continuous": continuous,
            "kl0/model_ids": [p.get("model_id") for p in rank_payloads],
        }
        return _make_rollout_fn_output(samples=samples, metrics=metrics)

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
