"""Slime Sample <-> KL0 Trace conversion and training-batch extraction helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ...audit import Trace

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
    return Trace(request_id, str(versions[0]), tuple(sample.tokens), tuple(values))


def extract_prompt_tokens(sample: Any, *, tokenizer: Any = None) -> tuple[int, ...]:
    """Extract prompt token IDs from a slime ``Sample`` prior to generation."""
    raw_tokens = getattr(sample, "tokens", None)
    resp_len = getattr(sample, "response_length", None) or 0
    if raw_tokens:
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
    return "completed" if stop_reason == "eos" else ("truncated" if stop_reason == "max_tokens" else stop_reason)


def apply_trace_to_sample(
    sample: Any,
    trace: Trace,
    *,
    rollout_id: int | None = None,
    tokenizer: Any = None,
    stop_reason: str | None = None,
    status: Any = None,
    backend: str = "shared_megatron",
    extra_metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Backfill a slime ``Sample`` with original rollout tokens, logprobs, and version metadata."""
    resp_len = len(trace.logprobs)
    resp_tokens = list(trace.tokens[-resp_len:])

    sample.tokens = list(trace.tokens)
    sample.response_length = resp_len
    sample.rollout_log_probs = list(trace.logprobs)
    sample.weight_versions = [trace.weight_version]
    sample.loss_mask = [1] * resp_len

    if tokenizer is not None:
        decode = getattr(tokenizer, "decode", None)
        if callable(decode):
            sample.response = decode(resp_tokens, skip_special_tokens=False)
    elif not hasattr(sample, "response") or getattr(sample, "response") is None:
        sample.response = ""

    if rollout_id is not None:
        sample.rollout_id = rollout_id

    resolved_status = _resolve_sample_status(sample, stop_reason=stop_reason, status=status)
    if resolved_status is not None:
        sample.status = resolved_status

    meta = getattr(sample, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
    meta["kl0_request_id"] = trace.request_id
    meta["kl0_weight_version"] = trace.weight_version
    meta["kl0_backend"] = backend
    if stop_reason is not None:
        meta["kl0_stop_reason"] = stop_reason
    if extra_metadata:
        meta.update(dict(extra_metadata))
    sample.metadata = meta
    return sample


def training_traces_from_rollout_data(
    rollout_data: Mapping[str, Any],
    *,
    weight_version: str | int,
    request_ids: Sequence[str] | None = None,
    rank: int = 0,
    rollout_id: int = 0,
) -> list[tuple[Trace, Trace]]:
    """Extract ``(rollout_trace, training_trace)`` pairs from slime actor ``rollout_data``.

    Designed for ``MegatronTrainRayActor.train_actor`` / ``rollout_data_postprocess`` right
    after pre-update ``compute_log_prob`` and before ``train(...)`` steps the optimizer.
    """
    version = str(weight_version)
    if not version.strip():
        raise ValueError("missing weight_version")

    tokens_list = rollout_data.get("tokens")
    resp_lengths = rollout_data.get("response_lengths")
    rollout_lps = rollout_data.get("rollout_log_probs")
    train_lps = rollout_data.get("log_probs")
    loss_masks = rollout_data.get("loss_masks")
    batch_versions = rollout_data.get("weight_versions")

    if tokens_list is None or resp_lengths is None:
        raise ValueError("rollout_data missing tokens or response_lengths")
    if rollout_lps is None:
        raise ValueError("rollout_data missing original rollout_log_probs")
    if train_lps is None:
        raise ValueError("rollout_data missing training log_probs")

    count = len(tokens_list)
    if count == 0:
        raise ValueError("rollout_data contains no sequences")
    if len(resp_lengths) != count or len(rollout_lps) != count or len(train_lps) != count:
        raise ValueError("rollout_data field lengths do not match")

    ids = (
        list(request_ids)
        if request_ids is not None
        else list(rollout_data.get("kl0_request_ids") or [f"r{rollout_id}-rank{rank}-s{i}" for i in range(count)])
    )
    if len(ids) != count:
        raise ValueError("request_ids length does not match rollout_data")

    pairs: list[tuple[Trace, Trace]] = []
    for idx in range(count):
        seq = tuple(int(t) for t in _to_python_list(tokens_list[idx]))
        n = int(resp_lengths[idx])
        r_lp = tuple(_to_python_list(rollout_lps[idx]))
        t_lp = tuple(_to_python_list(train_lps[idx]))
        if n <= 0 or n >= len(seq):
            raise ValueError(f"invalid response_length {n} for sequence length {len(seq)}")
        if len(r_lp) != n or len(t_lp) != n:
            raise ValueError("rollout_log_probs and training log_probs must match response_length")
        if loss_masks is not None:
            mask = _to_python_list(loss_masks[idx])
            if len(mask) != n or any(int(x) != 1 for x in mask):
                raise ValueError("masked or partial responses require explicit alignment")
        sample_version = version
        if batch_versions is not None:
            raw_v = batch_versions[idx]
            if isinstance(raw_v, (list, tuple)):
                if not raw_v or len({str(v) for v in raw_v}) != 1:
                    raise ValueError("sample spans missing or multiple weight versions")
                sample_version = str(raw_v[0])
            else:
                sample_version = str(raw_v)
            if sample_version != version:
                raise ValueError(f"rollout_data weight_version {sample_version!r} != expected {version!r}")
        req_id = str(ids[idx])
        pairs.append((Trace(req_id, sample_version, seq, r_lp), Trace(req_id, version, seq, t_lp)))
    return pairs


__all__ = [
    "apply_trace_to_sample",
    "extract_prompt_tokens",
    "from_sample",
    "training_traces_from_rollout_data",
]
