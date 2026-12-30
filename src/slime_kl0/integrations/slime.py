"""Read original engine output before slime performs any training-side replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..audit import Trace

if TYPE_CHECKING:
    from slime.utils.types import Sample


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
