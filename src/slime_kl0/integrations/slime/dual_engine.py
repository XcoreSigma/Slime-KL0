"""Audit-only slime hooks for dual-engine (SGLang + Megatron) consistency monitoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from ...audit import AuditResult, Trace, compare
from ...audit.distributed import synchronized_audit
from ...backends import Backend, EngineMode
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

    @property
    def mode(self) -> EngineMode:
        return Backend(self.backend).mode

    @property
    def exact(self) -> bool:
        return (
            self.positions > 0
            and self.bit_diffs == 0
            and not self.missing_rollout_ids
            and not self.version_mismatches
            and not self.in_transit_mutations
        )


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
    ) -> DualEngineAuditReport:
        """Compare pre-update trainer ``log_probs`` against original rollout traces (audit-only).

        Requires an explicit ``training_weight_version`` so stale rollout versions can never pass
        by inheriting the rollout's own label. Never mutates ``rollout_data`` and never substitutes
        trainer logprobs for missing rollout logprobs.
        """
        train_ver = _identifier(training_weight_version, "explicit training_weight_version")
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
        missing_ids: list[str] = []
        version_mismatches: list[tuple[str, str, str]] = []
        in_transit_mutations: list[str] = []
        per_request: dict[str, AuditResult] = {}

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
            if rollout_trace.weight_version != train_ver:
                version_mismatches.append((req_id, rollout_trace.weight_version, train_ver))
                continue

            train_trace = Trace(req_id, train_ver, seq, t_lp)
            res = compare(rollout_trace, train_trace)
            per_request[req_id] = res
            pairs.append((rollout_trace, train_trace))
            positions += res.positions
            bit_diffs += res.bit_diffs
            max_abs = max(max_abs, res.max_abs)
            if first_diff is None and res.first_diff is not None:
                first_diff = (req_id, res.first_diff)

        report = DualEngineAuditReport(
            rollout_id=int(rollout_id),
            rank=int(rank),
            backend=self.backend,
            weight_version=train_ver,
            compared_requests=len(per_request),
            positions=positions,
            bit_diffs=bit_diffs,
            max_abs=max_abs,
            first_diff=first_diff,
            missing_rollout_ids=tuple(missing_ids),
            version_mismatches=tuple(version_mismatches),
            in_transit_mutations=tuple(in_transit_mutations),
            per_request=per_request,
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
        lines = [
            json.dumps(
                {
                    "backend": self.backend,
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


__all__ = [
    "audit_batch",
    "capture_sample",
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
        save_sample(getattr(args, "kl0_trace_dir", None), rollout_id, sample)
    return sample


@synchronized_audit
def audit_batch(args, rollout_id, rollout_data):
    """Importable trainer hook. A job must provide its own current policy version."""
    from tempfile import TemporaryDirectory
    import os

    from .evidence import load_batch

    policy = backend_policy(args, Backend.SGLANG)
    directory = getattr(args, "kl0_trace_dir", None)
    batch = load_batch(directory, rollout_id, rollout_data)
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
    )
    root = Path(directory) / f"rollout-{rollout_id}"
    target = root / f"rank-{rank}.jsonl"
    with TemporaryDirectory(dir=root) as tmp:
        os.link(recorder.write_jsonl(Path(tmp) / target.name), target)
    if policy is AuditPolicy.STRICT and not report.exact:
        raise DualEngineAuditError(f"{report.bit_diffs}/{report.positions} bit differences in {target}")
    return report
