"""Slime Sample <-> KL0 Trace conversion and training-batch extraction helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ...audit import Trace
from ...backends import Backend

if TYPE_CHECKING:
    from slime.utils.types import Sample


def _to_python_list(values: Any) -> list[Any]:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        out = values.tolist()
        if isinstance(out, list):
            return out
        return [out]
    return list(values)


def from_sample(sample: Sample, *, request_id: str) -> Trace:
    """Snapshot one unmasked slime response with a known, uniform policy version."""
    versions = getattr(sample, "weight_versions", None)
    if not isinstance(versions, (list, tuple)) or not versions:
        raise ValueError("missing rollout weight_versions")
    if any(type(v) not in (str, int) or not str(v).strip() for v in versions):
        raise ValueError("invalid weight_versions")
    if len({str(v) for v in versions}) != 1:
        raise ValueError("sample spans multiple weight versions")
    n = sample.response_length
    values = getattr(sample, "rollout_log_probs", None)
    if type(n) is not int or n <= 0 or values is None or len(values) != n:
        raise ValueError("expected one original rollout_log_probs value per response token")
    mask = getattr(sample, "loss_mask", None)
    if mask is not None and (len(mask) != n or any(x != 1 for x in mask)):
        raise ValueError("masked or partial responses require explicit alignment")
    return Trace(
        request_id, str(versions[0]), tuple(_to_python_list(sample.tokens)), tuple(_to_python_list(values))
    )


def extract_prompt_tokens(sample: Any, *, tokenizer: Any = None) -> tuple[int, ...]:
    """Extract prompt token IDs from a slime ``Sample`` prior to generation."""
    raw_tokens = getattr(sample, "tokens", None)
    resp_len = getattr(sample, "response_length", None) or 0
    if raw_tokens is not None and len(raw_tokens):
        seq = [int(t) for t in _to_python_list(raw_tokens)]
        if resp_len:
            if type(resp_len) is not int or resp_len < 0 or resp_len >= len(seq):
                raise ValueError("invalid response_length on prompt sample")
            seq = seq[: len(seq) - resp_len]
        if seq:
            return tuple(seq)

    prompt = getattr(sample, "prompt", None)
    if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
        tokens = tuple(prompt)
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("invalid prompt token sequence on sample")
        return tokens
    if isinstance(prompt, str) and prompt:
        if tokenizer is None:
            raise ValueError("tokenizer is required to encode a text sample.prompt")
        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            encoded = encode(prompt, add_special_tokens=False)
        else:
            encoded = tokenizer(prompt)["input_ids"]
        tokens = tuple(int(t) for t in _to_python_list(encoded))
        if not tokens:
            raise ValueError("tokenizer returned empty prompt tokens")
        return tokens
    raise ValueError("sample has neither prompt tokens nor an encodable prompt")


def _resolve_sample_status(sample: Any, *, stop_reason: str | None, status: Any) -> Any:
    if status is not None:
        return status
    if stop_reason is None:
        return getattr(sample, "status", None)
    status_enum = getattr(type(sample), "Status", None)
    if status_enum is not None:
        if stop_reason == "eos" and hasattr(status_enum, "COMPLETED"):
            return status_enum.COMPLETED
        if stop_reason == "max_tokens" and hasattr(status_enum, "TRUNCATED"):
            return status_enum.TRUNCATED
        if hasattr(status_enum, "COMPLETED"):
            return status_enum.COMPLETED
    return (
        "completed" if stop_reason == "eos" else ("truncated" if stop_reason == "max_tokens" else stop_reason)
    )


def apply_trace_to_sample(
    sample: Any,
    trace: Trace,
    *,
    rollout_id: int | None = None,
    tokenizer: Any = None,
    decoded_response: str | None = None,
    stop_reason: str | None = None,
    status: Any = None,
    backend: str = Backend.MEGATRON.value,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Backfill a slime ``Sample`` with original rollout tokens, logprobs, and version metadata."""
    provider = Backend(backend)
    provider.require_available()
    resp_len = len(trace.logprobs)
    resp_tokens = list(trace.tokens[-resp_len:])

    sample.tokens = list(trace.tokens)
    sample.response_length = resp_len
    sample.rollout_log_probs = list(trace.logprobs)
    sample.weight_versions = [trace.weight_version]
    sample.loss_mask = [1] * resp_len

    if decoded_response is not None:
        sample.response = decoded_response
    elif tokenizer is not None:
        decode = getattr(tokenizer, "decode", None)
        if callable(decode):
            sample.response = decode(resp_tokens, skip_special_tokens=False)
    elif not hasattr(sample, "response") or getattr(sample, "response") is None:
        sample.response = ""

    resolved_status = _resolve_sample_status(sample, stop_reason=stop_reason, status=status)
    if resolved_status is not None:
        sample.status = resolved_status

    meta = getattr(sample, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
    if extra_metadata:
        meta.update(dict(extra_metadata))
    # slime groups loss denominators by Sample.rollout_id (one execution).
    # A training iteration can contain many independent executions.
    if rollout_id is not None:
        meta["kl0_rollout_id"] = rollout_id
    meta["kl0_request_id"] = trace.request_id
    meta["kl0_weight_version"] = trace.weight_version
    meta["kl0_backend"] = provider.value
    meta["kl0_architecture"] = provider.architecture.value
    meta["kl0_engine_mode"] = provider.mode.value
    if stop_reason is not None:
        meta["kl0_stop_reason"] = stop_reason
    sample.metadata = meta
    return sample


def _identifier(value: Any, field: str) -> str:
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError(f"missing or invalid {field}")
    return str(value)


def _version(value: Any) -> str:
    parts = value if isinstance(value, (list, tuple)) else [value]
    versions = {_identifier(part, "weight_version") for part in parts}
    if len(versions) != 1:
        raise ValueError("sample spans missing or multiple weight_versions")
    return versions.pop()


def _batch_ids(data, count, request_ids, rollout_id):
    if not count:
        raise ValueError("rollout_data contains no sequences")
    for field in (
        "tokens",
        "response_lengths",
        "log_probs",
        "rollout_log_probs",
        "loss_masks",
        "weight_versions",
        "sample_indices",
        "kl0_request_ids",
    ):
        if data.get(field) is not None and len(data[field]) != count:
            raise ValueError(f"{field} length does not match rollout_data")
    ids = request_ids if request_ids is not None else data.get("kl0_request_ids")
    if ids is None and data.get("sample_indices") is not None:
        ids = [
            f"r{rollout_id}-idx{_identifier(i, 'sample index')}"
            for i in _to_python_list(data["sample_indices"])
        ]
    if not isinstance(ids, (list, tuple)) or len(ids) != count:
        raise ValueError("expected one request ID per sequence")
    ids = [_identifier(i, "request ID") for i in ids]
    if len(set(ids)) != count:
        raise ValueError("duplicate request IDs")
    if request_ids is not None and data.get("kl0_request_ids") is not None:
        if ids != [str(v) for v in data["kl0_request_ids"]]:
            raise ValueError("request IDs disagree with rollout_data")
    return ids


def _response(data, idx):
    seq = tuple(_to_python_list(data["tokens"][idx]))
    n = data["response_lengths"][idx]
    if hasattr(n, "item"):
        n = n.item()
    if type(n) is not int or not 0 < n < len(seq):
        raise ValueError("invalid response_length")
    if data.get("loss_masks") is not None:
        mask = _to_python_list(data["loss_masks"][idx])
        if len(mask) != n or any(x != 1 for x in mask):
            raise ValueError("masked or partial responses require explicit alignment")
    return seq, n


def training_traces_from_rollout_data(
    rollout_data: Mapping[str, Any],
    *,
    weight_version: str | int,
    request_ids: Sequence[str] | None = None,
    rank: int = 0,
    rollout_id: int = 0,
) -> list[tuple[Trace, Trace]]:
    """Require independent rollout evidence before comparing trainer scores."""
    version = _identifier(weight_version, "training weight_version")
    for key in ("tokens", "response_lengths", "rollout_log_probs", "log_probs", "weight_versions"):
        if rollout_data.get(key) is None:
            raise ValueError(f"rank {rank} rollout_data missing {key}")
    ids = _batch_ids(rollout_data, len(rollout_data["tokens"]), request_ids, rollout_id)
    pairs = []
    for idx, req_id in enumerate(ids):
        seq, n = _response(rollout_data, idx)
        r_lp = tuple(_to_python_list(rollout_data["rollout_log_probs"][idx]))
        t_lp = tuple(_to_python_list(rollout_data["log_probs"][idx]))
        if len(r_lp) != n or len(t_lp) != n:
            raise ValueError("rollout_log_probs and training log_probs must match response_length")
        sample_version = _version(rollout_data["weight_versions"][idx])
        if sample_version != version:
            raise ValueError(f"rollout_data weight_version {sample_version!r} != expected {version!r}")
        pairs.append((Trace(req_id, sample_version, seq, r_lp), Trace(req_id, version, seq, t_lp)))
    return pairs


__all__ = [
    "apply_trace_to_sample",
    "extract_prompt_tokens",
    "from_sample",
    "training_traces_from_rollout_data",
]
