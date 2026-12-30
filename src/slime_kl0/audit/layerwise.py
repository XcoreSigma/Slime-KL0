"""Validate and summarize JSON from slime's GLM layer comparator."""

import math


def summarize_layers(report: dict, *, expected_layers: int) -> dict:
    """Locate the first nonzero visible boundary without inferring logprob equality."""
    if type(expected_layers) is not int or expected_layers <= 0:
        raise ValueError("expected a positive layer count")
    if not isinstance(report, dict) or not isinstance(report.get("layers"), dict):
        raise TypeError("missing layer statistics")
    layers = report["layers"]
    if set(layers) != {str(i) for i in range(expected_layers)}:
        raise ValueError("layer indices must cover the complete expected range")
    mapping = report.get("request_mapping")
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(type(v) is not int or v < 0 for v in mapping.values())
    ):
        raise ValueError("invalid or missing request mapping")
    first = None
    coverage = None
    for i in range(expected_layers):
        row = layers[str(i)]
        if not isinstance(row, dict):
            raise TypeError(f"invalid layer {i}")
        size = (row.get("tokens"), row.get("numel"))
        if any(type(n) is not int or n <= 0 for n in size) or size[1] % size[0]:
            raise ValueError(f"invalid coverage at layer {i}")
        if coverage is not None and size != coverage:
            raise ValueError(f"unequal coverage at layer {i}")
        coverage = size
        peak, mean = row.get("max_abs"), row.get("mean_abs")
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in (peak, mean)):
            raise ValueError(f"invalid hidden-state differences at layer {i}")
        if mean > peak and not math.isclose(mean, peak, rel_tol=1e-6):
            raise ValueError(f"inconsistent statistics at layer {i}")
        if peak and first is None:
            first = i
    return {
        "layers": expected_layers,
        "requests": len(mapping),
        "tokens_per_layer": coverage[0],
        "elements_per_layer": coverage[1],
        "first_differing_layer": first,
        "zero_abs": first is None,
    }
