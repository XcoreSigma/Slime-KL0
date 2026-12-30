"""Audit-only slime hooks for dual-engine (SGLang + Megatron) consistency monitoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from struct import Struct
from typing import Any

from ...audit import AuditResult, Trace, compare

_FP32 = Struct("!f")
from ...audit.distributed import synchronized_audit
from ...backends import Architecture, Backend, EngineMode
from ...backends.sglang import from_response as sglang_from_response
from ...config import AuditPolicy
from .options import backend_policy
from .samples import _batch_ids, _identifier, _response, _to_python_list, _version, from_sample


class DualEngineAuditError(RuntimeError):
    """Raised only when dual-engine audit is explicitly configured with ``strict=True``."""


@dataclass(frozen=True)
class DualEngineAuditReport:
    """Non-destructive audit summary comparing SGLang rollout traces against Megatron replay."""

    rollout_id: int
    rank: int
    backend: str
    weight_version: str
    compared_requests: int
    positions: int
    bit_diffs: int
    max_abs: float
    first_diff: tuple[str, int] | None
    missing_rollout_ids: tuple[str, ...] = ()
    version_mismatches: tuple[tuple[str, str, str], ...] = ()
    in_transit_mutations: tuple[str, ...] = ()
    per_request: dict[str, AuditResult] = field(default_factory=dict)
    weight_version_lags: dict[str, int] = field(default_factory=dict)
    stale_positions: int = 0
    stale_bit_diffs: int = 0
    stale_max_abs: float | None = None
    stale_first_diff: tuple[str, int] | None = None
    stale_per_request: dict[str, AuditResult] = field(default_factory=dict)

    @property
    def architecture(self) -> Architecture:
        return Backend(self.backend).architecture

    @property
    def mode(self) -> EngineMode:
        return Backend(self.backend).mode

    @property
    def max_weight_version_lag(self) -> int:
        return max(self.weight_version_lags.values(), default=0)

    @property
    def mean_weight_version_lag(self) -> float:
        if not self.weight_version_lags:
            return 0.0
        return sum(self.weight_version_lags.values()) / len(self.weight_version_lags)

    @property
    def same_version_requests(self) -> int:
        return len(self.per_request)

    @property
    def same_version_positions(self) -> int:
        return self.positions

    @property
    def same_version_bit_diffs(self) -> int | None:
        return self.bit_diffs if self.positions > 0 else None

    @property
    def same_version_max_abs(self) -> float | None:
        return self.max_abs if self.positions > 0 else None

    @property
    def stale_requests(self) -> int:
        return len(self.stale_per_request) or sum(1 for lag in self.weight_version_lags.values() if lag > 0)

    @property
    def consumed_requests(self) -> int:
        return self.compared_requests

    @property
    def consumed_positions(self) -> int:
        return self.positions + self.stale_positions

    @property
    def exact(self) -> bool:
        return (
            self.positions > 0
            and self.bit_diffs == 0
            and self.stale_requests == 0
            and self.stale_positions == 0
            and self.max_weight_version_lag == 0
            and not self.missing_rollout_ids
            and not self.version_mismatches
            and not self.in_transit_mutations
        )

    def to_summary_dict(self) -> dict[str, Any]:
        sv_covered = self.positions > 0
        st_covered = self.stale_positions > 0
        return {
            "rollout_id": self.rollout_id,
            "rank": self.rank,
            "backend": self.backend,
            "architecture": self.architecture.value,
            "mode": self.mode.value,
            "weight_version": self.weight_version,
            "compared_requests": self.compared_requests,
            "consumed_requests": self.consumed_requests,
            "consumed_positions": self.consumed_positions,
            "positions": self.positions,
            "bit_diffs": self.bit_diffs if sv_covered else None,
            "max_abs": self.max_abs if sv_covered else None,
            "first_diff": list(self.first_diff) if (sv_covered and self.first_diff is not None) else None,
            "same_version_requests": self.same_version_requests,
            "same_version_positions": self.positions,
            "same_version_bit_diffs": self.bit_diffs if sv_covered else None,
            "same_version_max_abs": self.max_abs if sv_covered else None,
            "same_version_first_diff": (
                list(self.first_diff) if (sv_covered and self.first_diff is not None) else None
            ),
            "stale_requests": self.stale_requests,
            "stale_positions": self.stale_positions,
            "stale_bit_diffs": self.stale_bit_diffs if st_covered else None,
            "stale_max_abs": self.stale_max_abs if st_covered else None,
            "stale_first_diff": (
                list(self.stale_first_diff) if (st_covered and self.stale_first_diff is not None) else None
            ),
            "kl0_covered": sv_covered,
            "max_weight_version_lag": self.max_weight_version_lag,
            "mean_weight_version_lag": self.mean_weight_version_lag,
            "weight_version_lags": dict(self.weight_version_lags),
            "missing_rollout_ids": list(self.missing_rollout_ids),
            "version_mismatches": [list(item) for item in self.version_mismatches],
            "in_transit_mutations": list(self.in_transit_mutations),
            "exact": self.exact,
        }


def _compare_stale_logprobs(rollout: Trace, training: Trace) -> AuditResult:
    """Measure off-policy FP32 logprob drift across different weight versions without relabeling."""
    if rollout.request_id != training.request_id:
        raise ValueError("mismatched request_id")
    if rollout.tokens != training.tokens:
        raise ValueError("mismatched tokens")
    if len(rollout.logprobs) != len(training.logprobs):
        raise ValueError("mismatched response length")
    if rollout.weight_version == training.weight_version:
        raise ValueError("expected distinct weight versions for stale comparison")
    count = 0
    first = None
    max_abs = 0.0
    for i, (left, right) in enumerate(zip(rollout.logprobs, training.logprobs, strict=True)):
        if _FP32.pack(left) != _FP32.pack(right):
            if first is None:
                first = i
            count += 1
            max_abs = max(max_abs, abs(left - right))
    return AuditResult(len(rollout.logprobs), count, max_abs, first)


def _parse_nonneg_int_version(version: str) -> int | None:
    if version.isascii() and version.isdigit():
        return int(version)
    return None


def _is_async_dual_engine(args: Any) -> bool:
    if getattr(args, "kl0_allow_stale_versions", False):
        return True
    rollout_fn = getattr(args, "rollout_function_path", None) or ""
    return "fully_async" in str(rollout_fn)


def _trace_to_dict(trace: Trace) -> dict[str, Any]:
    return {
        "request_id": trace.request_id,
        "weight_version": trace.weight_version,
        "tokens": list(trace.tokens),
        "logprobs": list(trace.logprobs),
    }


def _default_sample_request_id(sample: Any, *, rollout_id: int | None, seq_idx: int) -> str:
    meta = getattr(sample, "metadata", None)
    if isinstance(meta, Mapping) and meta.get("kl0_request_id"):
        return str(meta["kl0_request_id"])
    idx = getattr(sample, "index", None)
    if idx is not None:
        return f"r{rollout_id}-idx{idx}" if rollout_id is not None else str(idx)
    return f"r{rollout_id}-s{seq_idx}" if rollout_id is not None else f"s{seq_idx}"


class DualEngineAuditRecorder:
    """Collects original rollout traces and audits pre-update Megatron logprobs without altering training.

    Intended to plug into slime's standard dual-engine hooks:
    1. ``--rollout-sample-hook-path`` via ``make_rollout_sample_hook(recorder)``
    2. ``--rollout-data-postprocess-path`` via ``make_rollout_data_postprocess_hook(recorder)``
    """

    def __init__(self, *, backend: str = "sglang") -> None:
        if backend != "sglang":
            raise ValueError(f"unsupported dual-engine audit backend: {backend!r}")
        self.backend = backend
        self._rollout_traces: dict[tuple[int | None, str], Trace] = {}
        self._sample_counter = 0
        self.reports: list[DualEngineAuditReport] = []
        self.pairs: list[tuple[Trace, Trace]] = []

    def record_sample(
        self,
        sample: Any,
        *,
        rollout_id: int | None = None,
        request_id: str | None = None,
    ) -> Trace:
        """Snapshot original rollout fields from a slime ``Sample`` before reward/replay."""
        req_id = request_id or _default_sample_request_id(
            sample,
            rollout_id=rollout_id,
            seq_idx=self._sample_counter,
        )
        self._sample_counter += 1
        trace = from_sample(sample, request_id=req_id)
        self._remember(rollout_id, trace)
        return trace

    def record_sglang_response(
        self,
        response: Mapping[str, Any],
        *,
        request_id: str,
        prompt_tokens: Sequence[int],
        rollout_id: int | None = None,
    ) -> Trace:
        """Snapshot a raw non-streaming SGLang HTTP response directly."""
        trace = sglang_from_response(response, request_id=request_id, prompt_tokens=prompt_tokens)
        self._remember(rollout_id, trace)
        return trace

    def _remember(self, rollout_id, trace):
        key = (rollout_id, trace.request_id)
        if key in self._rollout_traces:
            raise ValueError(f"duplicate rollout evidence for {key}")
        self._rollout_traces[key] = trace

    def get_rollout_trace(self, request_id: str, *, rollout_id: int | None = None) -> Trace | None:
        return self._rollout_traces.get((rollout_id, request_id))

    def audit_training_batch(
        self,
        rollout_id: int,
        rollout_data: Mapping[str, Any],
        *,
        training_weight_version: str | int,
        rank: int = 0,
        request_ids: Sequence[str] | None = None,
        strict: bool = False,
        fail_on_missing: bool = False,
        allow_stale_versions: bool = False,
    ) -> DualEngineAuditReport:
        """Compare pre-update trainer ``log_probs`` against original rollout traces (audit-only).

        Requires an explicit ``training_weight_version`` so stale rollout versions can never pass
        by inheriting the rollout's own label. Never mutates ``rollout_data`` and never substitutes
        trainer logprobs for missing rollout logprobs.

        When ``allow_stale_versions=True`` (for off-policy async dual-engine rollouts in report
        mode only), older integer rollout versions ``<= training_weight_version`` are measured
        instead of skipped and their policy age is recorded in ``weight_version_lags``. Future or
        non-numeric mismatched versions are still rejected.
        """
        if allow_stale_versions and strict:
            raise ValueError("allow_stale_versions requires report policy (cannot combine with strict=True)")
        train_ver = _identifier(training_weight_version, "explicit training_weight_version")
        train_ver_int = _parse_nonneg_int_version(train_ver)
        tokens_list = rollout_data.get("tokens")
        resp_lengths = rollout_data.get("response_lengths")
        train_lps = rollout_data.get("log_probs")
        batch_rollout_lps = rollout_data.get("rollout_log_probs")
        batch_versions = rollout_data.get("weight_versions")

        if tokens_list is None or resp_lengths is None or train_lps is None:
            raise ValueError("rollout_data missing tokens, response_lengths, or training log_probs")
        count = len(tokens_list)
        ids = _batch_ids(rollout_data, count, request_ids, rollout_id)
        pairs = []
        positions = 0
        bit_diffs = 0
        max_abs = 0.0
        first_diff: tuple[str, int] | None = None
        stale_positions = 0
        stale_bit_diffs = 0
        stale_max_abs: float | None = None
        stale_first_diff: tuple[str, int] | None = None
        missing_ids: list[str] = []
        version_mismatches: list[tuple[str, str, str]] = []
        in_transit_mutations: list[str] = []
        per_request: dict[str, AuditResult] = {}
        stale_per_request: dict[str, AuditResult] = {}
        weight_version_lags: dict[str, int] = {}

        for idx in range(count):
            req_id = ids[idx]
            seq, n = _response(rollout_data, idx)
            t_lp = tuple(_to_python_list(train_lps[idx]))

            if len(t_lp) != n:
                raise ValueError("training log_probs length does not match response_length")
            rollout_trace = self.get_rollout_trace(req_id, rollout_id=rollout_id)
            if rollout_trace is None:
                if batch_rollout_lps is None or batch_versions is None:
                    missing_ids.append(req_id)
                    continue
                v_str = _version(batch_versions[idx])
                r_lp = tuple(_to_python_list(batch_rollout_lps[idx]))
                if len(r_lp) != n:
                    missing_ids.append(req_id)
                    continue
                rollout_trace = Trace(req_id, v_str, seq, r_lp)
            elif batch_rollout_lps is not None:
                r_lp_now = tuple(_to_python_list(batch_rollout_lps[idx]))
                if len(r_lp_now) == len(rollout_trace.logprobs):
                    probe = Trace(req_id, rollout_trace.weight_version, rollout_trace.tokens, r_lp_now)
                    if compare(rollout_trace, probe).bit_diffs > 0:
                        in_transit_mutations.append(req_id)
                else:
                    in_transit_mutations.append(req_id)

            if batch_versions is not None and _version(batch_versions[idx]) != rollout_trace.weight_version:
                raise ValueError("in-transit weight_version mismatch")

            lag = 0
            if rollout_trace.weight_version != train_ver:
                if not allow_stale_versions:
                    version_mismatches.append((req_id, rollout_trace.weight_version, train_ver))
                    continue
                rollout_ver_int = _parse_nonneg_int_version(rollout_trace.weight_version)
                if rollout_ver_int is None or train_ver_int is None or rollout_ver_int > train_ver_int:
                    version_mismatches.append((req_id, rollout_trace.weight_version, train_ver))
                    continue
                lag = train_ver_int - rollout_ver_int

            train_trace = Trace(req_id, train_ver, seq, t_lp)
            weight_version_lags[req_id] = lag
            if lag == 0:
                res = compare(rollout_trace, train_trace)
                pairs.append((rollout_trace, train_trace))
                per_request[req_id] = res
                positions += res.positions
                bit_diffs += res.bit_diffs
                max_abs = max(max_abs, res.max_abs)
                if first_diff is None and res.first_diff is not None:
                    first_diff = (req_id, res.first_diff)
            else:
                # Never relabel stale traces or mix off-policy drift into same-version KL0 metrics.
                res = _compare_stale_logprobs(rollout_trace, train_trace)
                stale_per_request[req_id] = res
                stale_positions += res.positions
                stale_bit_diffs += res.bit_diffs
                stale_max_abs = res.max_abs if stale_max_abs is None else max(stale_max_abs, res.max_abs)
                if stale_first_diff is None and res.first_diff is not None:
                    stale_first_diff = (req_id, res.first_diff)

        report = DualEngineAuditReport(
            rollout_id=int(rollout_id),
            rank=int(rank),
            backend=self.backend,
            weight_version=train_ver,
            compared_requests=len(per_request) + len(stale_per_request),
            positions=positions,
            bit_diffs=bit_diffs,
            max_abs=max_abs,
            first_diff=first_diff,
            missing_rollout_ids=tuple(missing_ids),
            version_mismatches=tuple(version_mismatches),
            in_transit_mutations=tuple(in_transit_mutations),
            per_request=per_request,
            weight_version_lags=weight_version_lags,
            stale_positions=stale_positions,
            stale_bit_diffs=stale_bit_diffs,
            stale_max_abs=stale_max_abs,
            stale_first_diff=stale_first_diff,
            stale_per_request=stale_per_request,
        )
        self.reports.append(report)
        self.pairs.extend(pairs)

        if fail_on_missing and (missing_ids or version_mismatches or in_transit_mutations):
            raise DualEngineAuditError(
                f"incomplete or mismatched dual-engine audit evidence at rollout_id={rollout_id}: "
                f"missing={missing_ids}, version_mismatches={version_mismatches}, "
                f"in_transit_mutations={in_transit_mutations}"
            )
        if strict and not report.exact:
            raise DualEngineAuditError(
                f"dual-engine audit mismatch at rollout_id={rollout_id}: "
                f"bit_diffs={bit_diffs}/{positions}, max_abs={max_abs}, "
                f"version_mismatches={version_mismatches}, missing={missing_ids}"
            )
        return report

    def write_jsonl(self, path: str | Path) -> Path:
        """Write collected ``(rollout, training)`` pairs in ``slime-kl0 audit`` JSONL format."""
        if not self.pairs or any(
            r.missing_rollout_ids or r.version_mismatches or r.in_transit_mutations for r in self.reports
        ):
            raise DualEngineAuditError("cannot export incomplete or corrupted audit evidence")
        target = Path(path)
        backend = Backend(self.backend)
        lines = [
            json.dumps(
                {
                    "backend": self.backend,
                    "architecture": backend.architecture.value,
                    "mode": backend.mode.value,
                    "rollout": _trace_to_dict(rollout_trace),
                    "training": _trace_to_dict(train_trace),
                },
                sort_keys=True,
                allow_nan=False,
            )
            for rollout_trace, train_trace in self.pairs
        ]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return target


def make_rollout_sample_hook(
    recorder: DualEngineAuditRecorder,
    *,
    request_id_fn: Callable[[Any, int | None], str] | None = None,
    ignore_eval: bool = True,
) -> Callable[..., Any]:
    """Build a slime ``--rollout-sample-hook-path`` callable for audit-only snapshotting."""

    def sample_hook(
        args: Any, sample: Any, *, rollout_id: int | None = None, evaluation: bool = False
    ) -> Any:
        if evaluation and ignore_eval:
            return sample
        req_id = request_id_fn(sample, rollout_id) if request_id_fn is not None else None
        recorder.record_sample(sample, rollout_id=rollout_id, request_id=req_id)
        return sample

    return sample_hook


def make_rollout_data_postprocess_hook(
    recorder: DualEngineAuditRecorder,
    *,
    strict: bool = False,
    fail_on_missing: bool = False,
    rank_getter: Callable[[Any], int] | None = None,
    training_version_getter: Callable[[Any, int, Mapping[str, Any]], str | int] | None = None,
) -> Callable[[Any, int, Mapping[str, Any]], None]:
    """Build a slime ``--rollout-data-postprocess-path`` callable for dual-engine auditing."""

    def postprocess(args: Any, rollout_id: int, rollout_data: Mapping[str, Any]) -> None:
        rank = rank_getter(args) if rank_getter is not None else int(getattr(args, "rank", 0) or 0)
        version = (
            training_version_getter(args, rollout_id, rollout_data)
            if training_version_getter is not None
            else getattr(args, "kl0_training_weight_version", None)
        )
        if version is None:
            raise ValueError("missing explicit training_weight_version for dual-engine postprocess hook")
        recorder.audit_training_batch(
            rollout_id,
            rollout_data,
            training_weight_version=version,
            rank=rank,
            strict=strict,
            fail_on_missing=fail_on_missing,
        )

    return postprocess


class DualEngineAuditActorMixin:
    """Non-invasive mixin keeping ``args.kl0_training_weight_version`` synced on Megatron actors.

    Leaves rollout, training math, and ``update_weights`` completely untouched while exposing
    the live ``weight_updater.weight_version`` to ``audit_batch`` on every rank in Sync or Async
    dual-engine runs.
    """

    def _sync_kl0_training_weight_version(self) -> str | None:
        args = getattr(self, "args", None)
        if args is not None and getattr(args, "rank", None) is None:
            rank = getattr(self, "rank", None)
            if rank is None:
                rank = getattr(self, "_rank", None)
            if rank is not None:
                args.rank = int(rank)
        updater = getattr(self, "weight_updater", None)
        version = getattr(updater, "weight_version", None) if updater is not None else None
        if version is not None and args is not None:
            args.kl0_training_weight_version = str(version)
            return str(version)
        return getattr(args, "kl0_training_weight_version", None)

    def train_actor(self, rollout_id: int, rollout_data: Any, external_data: Any = None) -> None:
        self._sync_kl0_training_weight_version()
        return super().train_actor(rollout_id, rollout_data, external_data=external_data)

    def update_weights(self) -> Any:
        out = super().update_weights()
        self._sync_kl0_training_weight_version()
        return out

    def get_kl0_dual_state(self) -> dict[str, Any]:
        version = self._sync_kl0_training_weight_version()
        rank = getattr(self, "rank", None)
        if rank is None:
            rank = getattr(self, "_rank", None)
        if rank is None:
            rank = getattr(getattr(self, "args", None), "rank", 0)
        peak_gib: float | None = None
        try:
            import torch

            if torch.cuda.is_available():
                peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 4)
        except ImportError:
            pass
        return {
            "rank": rank,
            "weight_version": version,
            "peak_gib": peak_gib,
        }


def create_dual_engine_audit_actor_cls(base_cls: type | None = None) -> type:
    """Create a ``MegatronTrainRayActor`` subclass with ``DualEngineAuditActorMixin``."""
    if base_cls is None:
        from slime.backends.megatron_utils.actor import MegatronTrainRayActor

        base_cls = MegatronTrainRayActor

    class DualEngineAuditTrainRayActor(DualEngineAuditActorMixin, base_cls):
        """Slime MegatronTrainRayActor with read-only KL0 dual-engine version tracking."""

    DualEngineAuditTrainRayActor.__name__ = f"KL0Dual{base_cls.__name__}"
    return DualEngineAuditTrainRayActor


__all__ = [
    "audit_batch",
    "capture_sample",
    "create_dual_engine_audit_actor_cls",
    "DualEngineAuditActorMixin",
    "DualEngineAuditError",
    "DualEngineAuditRecorder",
    "DualEngineAuditReport",
    "make_rollout_data_postprocess_hook",
    "make_rollout_sample_hook",
]


def capture_sample(args, sample, *, rollout_id=None, evaluation=False):
    """Importable slime hook for one original SGLang observation per sample."""
    from .evidence import save_sample

    if not evaluation:
        backend_policy(args, Backend.SGLANG)
        save_sample(
            getattr(args, "kl0_trace_dir", None),
            rollout_id,
            sample,
            allow_cross_rollout=_is_async_dual_engine(args),
        )
    return sample


@synchronized_audit
def audit_batch(args, rollout_id, rollout_data):
    """Importable trainer hook. A job must provide its own current policy version."""
    from tempfile import TemporaryDirectory
    import os

    from .evidence import load_batch

    policy = backend_policy(args, Backend.SGLANG)
    async_mode = _is_async_dual_engine(args)
    if async_mode and policy is AuditPolicy.STRICT:
        raise ValueError("async dual-engine audit requires report policy (cannot use strict)")
    directory = getattr(args, "kl0_trace_dir", None)
    batch = load_batch(directory, rollout_id, rollout_data, allow_cross_rollout=async_mode)
    rank = getattr(args, "rank", None)
    if type(rank) is not int or rank < 0:
        raise ValueError("expected an explicit global training rank")
    recorder = DualEngineAuditRecorder()
    report = recorder.audit_training_batch(
        rollout_id,
        batch,
        training_weight_version=getattr(args, "kl0_training_weight_version", None),
        rank=rank,
        fail_on_missing=True,
        allow_stale_versions=async_mode,
    )
    root = Path(directory) / f"rollout-{rollout_id}"
    root.mkdir(parents=True, exist_ok=True)
    summary_target = root / f"rank-{rank}.summary.json"
    with TemporaryDirectory(dir=root) as tmp:
        summary_tmp = Path(tmp) / summary_target.name
        summary_tmp.write_text(
            json.dumps(report.to_summary_dict(), sort_keys=True, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.link(summary_tmp, summary_target)
        if recorder.pairs:
            target = root / f"rank-{rank}.jsonl"
            os.link(recorder.write_jsonl(Path(tmp) / target.name), target)
    if policy is AuditPolicy.STRICT and not report.exact:
        raise DualEngineAuditError(f"{report.bit_diffs}/{report.positions} bit differences in {root / f'rank-{rank}.jsonl'}")
    return report
