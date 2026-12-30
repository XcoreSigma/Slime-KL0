# Modified for Slime-KL0.
"""Aggregate audit counts across ranks and checked optimizer steps."""

from __future__ import annotations

from typing import Any


def reduce_kl0_stats(local_stats: dict[str, Any], device: Any = "cuda") -> dict[str, Any]:
    """Sum bit_diffs/total_positions and take max_abs_lp_diff across distributed ranks."""
    import torch
    import torch.distributed as dist

    kv = torch.tensor(
        [
            float(local_stats["bit_diffs"]),
            float(local_stats["total_positions"]),
            float(local_stats["max_abs_lp_diff"]),
        ],
        dtype=torch.float64,
        device=device,
    )
    dist.all_reduce(kv[:2], op=dist.ReduceOp.SUM)
    dist.all_reduce(kv[2:], op=dist.ReduceOp.MAX)
    return {
        "bit_diffs": int(kv[0].item()),
        "total_positions": int(kv[1].item()),
        "max_abs_lp_diff": float(kv[2].item()),
    }


def merge_kl0_rep_stats(
    acc: dict[str, Any] | None,
    rep_stats: dict[str, Any],
    rep: int,
) -> dict[str, Any]:
    """Accumulate per-repetition KL0 audit statistics (e.g., rep=0 capture + rep=1 replay)."""
    if acc is None:
        return {
            "bit_diffs": int(rep_stats["bit_diffs"]),
            "total_positions": int(rep_stats["total_positions"]),
            "max_abs_lp_diff": float(rep_stats["max_abs_lp_diff"]),
            "checked_reps": [rep],
        }
    return {
        "bit_diffs": int(acc["bit_diffs"]) + int(rep_stats["bit_diffs"]),
        "total_positions": int(acc["total_positions"]) + int(rep_stats["total_positions"]),
        "max_abs_lp_diff": max(float(acc["max_abs_lp_diff"]), float(rep_stats["max_abs_lp_diff"])),
        "checked_reps": [*acc["checked_reps"], rep],
    }


def synchronized_audit(hook):
    """Require every actor rank to finish its pre-update hook before any rank trains.

    Only for synchronous jobs where the entire actor WORLD enters this hook once.
    Process crashes still require the launcher's distributed timeout and teardown.
    """
    from functools import wraps
    import sys

    @wraps(hook)
    def checked(*args, **kwargs):
        dist = sys.modules.get("torch.distributed")
        if dist is None or not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            return hook(*args, **kwargs)

        import torch

        device = "cuda" if dist.get_backend() == "nccl" else "cpu"
        failed = torch.zeros(1, dtype=torch.int32, device=device)
        try:
            report = hook(*args, **kwargs)
        except Exception:
            failed.fill_(1)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            raise
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            raise RuntimeError("another training rank failed the pre-update KL0 audit")
        return report

    return checked
