"""Compare original sampled-token log probabilities against a same-policy replay."""

from __future__ import annotations

import math
from dataclasses import dataclass
from struct import Struct
from struct import error as StructError

_FP32 = Struct("!f")


def _fp32(x: float) -> float:
    if type(x) not in (int, float):
        raise ValueError("logprobs must be numbers")
    try:
        value = _FP32.unpack(_FP32.pack(x))[0]
    except (OverflowError, StructError) as exc:
        raise ValueError("logprobs must fit FP32") from exc
    if not math.isfinite(value):
        raise ValueError("logprobs must be finite")
    return value


@dataclass(frozen=True)
class Trace:
    """One complete prompt + response with one logprob per response token."""

    request_id: str
    weight_version: str
    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]

    def __post_init__(self) -> None:
        for name in ("request_id", "weight_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.tokens, (list, tuple)) or not isinstance(self.logprobs, (list, tuple)):
            raise TypeError("tokens and logprobs must be arrays")
        if not 0 < len(self.logprobs) < len(self.tokens):
            raise ValueError("expected a non-empty prompt and response")
        if any(type(t) is not int or t < 0 for t in self.tokens):
            raise ValueError("expected non-negative integer token IDs")
        object.__setattr__(self, "tokens", tuple(self.tokens))
        object.__setattr__(self, "logprobs", tuple(_fp32(x) for x in self.logprobs))


@dataclass(frozen=True)
class AuditResult:
    positions: int
    bit_diffs: int
    max_abs: float
    first_diff: int | None


def compare(rollout: Trace, training: Trace) -> AuditResult:
    """Compare bits, including the sign of zero. Indices are response-relative."""
    for field in ("request_id", "weight_version", "tokens"):
        if getattr(rollout, field) != getattr(training, field):
            raise ValueError(f"mismatched {field}")
    if len(rollout.logprobs) != len(training.logprobs):
        raise ValueError("mismatched response length")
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
