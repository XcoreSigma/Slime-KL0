"""Exchange immutable sample observations across rollout and training processes."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ...audit import Trace, compare
from .samples import _batch_ids, _response, _to_python_list, _version, from_sample


def _index_path(directory, index):
    if type(index) is not int or index < 0:
        raise ValueError("expected non-negative sample index")
    if not directory:
        raise ValueError("missing shared trace directory")
    return Path(directory) / "by-index" / f"sample-{index}.json"


def _path(directory, rollout_id, index):
    if type(rollout_id) is not int or rollout_id < 0 or type(index) is not int or index < 0:
        raise ValueError("expected non-negative rollout and sample indices")
    if not directory:
        raise ValueError("missing shared trace directory")
    return Path(directory) / f"rollout-{rollout_id}" / f"sample-{index}.json"


def save_sample(directory, rollout_id, sample, *, allow_cross_rollout: bool = False):
    """Publish once. A job-specific directory must be visible to every worker."""
    if rollout_id is None:
        if not allow_cross_rollout:
            raise ValueError("expected non-negative rollout and sample indices")
        path = _index_path(directory, sample.index)
        secondary = None
        default_req_id = f"async-idx{sample.index}"
    else:
        path = _path(directory, rollout_id, sample.index)
        secondary = _index_path(directory, sample.index) if allow_cross_rollout else None
        default_req_id = f"r{rollout_id}-idx{sample.index}"

    request_id = (sample.metadata or {}).get("kl0_request_id", default_req_id)
    trace = from_sample(sample, request_id=request_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        json.dump(asdict(trace), tmp, allow_nan=False)
        tmp.flush()
        os.link(tmp.name, path)
    if secondary is not None:
        secondary.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, secondary)
    return trace


def load_batch(directory, rollout_id, rollout_data, *, allow_cross_rollout: bool = False):
    """Check actual DP row order against original tokens, logprobs and policy versions."""
    indices = rollout_data.get("sample_indices")
    if indices is None or rollout_data.get("rollout_log_probs") is None:
        raise ValueError("missing sample_indices or rollout_log_probs")
    if rollout_data.get("tokens") is None or rollout_data.get("response_lengths") is None:
        raise ValueError("missing tokens or response_lengths")
    indices = _to_python_list(indices)
    _batch_ids(rollout_data, len(indices), None, rollout_id)
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate sample indices")
    traces = []
    for i, index in enumerate(indices):
        path = _path(directory, rollout_id, index)
        if allow_cross_rollout and not path.is_file():
            fallback = _index_path(directory, index)
            if fallback.is_file():
                path = fallback
        trace = Trace(**json.loads(path.read_text(encoding="utf-8")))
        tokens, n = _response(rollout_data, i)
        values = _to_python_list(rollout_data["rollout_log_probs"][i])
        if n != len(values):
            raise ValueError("rollout_log_probs length does not match response_length")
        if (
            rollout_data.get("weight_versions") is not None
            and _version(rollout_data["weight_versions"][i]) != trace.weight_version
        ):
            raise ValueError("in-transit weight_version mismatch")
        if (
            rollout_data.get("kl0_request_ids") is not None
            and str(rollout_data["kl0_request_ids"][i]) != trace.request_id
        ):
            raise ValueError("in-transit request ID mismatch")
        if compare(trace, Trace(trace.request_id, trace.weight_version, tokens, values)).bit_diffs:
            raise ValueError("in-transit rollout logprob mismatch")
        traces.append(trace)
    if len({t.request_id for t in traces}) != len(traces):
        raise ValueError("duplicate request IDs in captured samples")
    return dict(
        rollout_data,
        kl0_request_ids=[t.request_id for t in traces],
        weight_versions=[t.weight_version for t in traces],
    )
