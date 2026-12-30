# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Shared Megatron training batch construction and single-step execution helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

from slime_kl0.megatron.integrations.megatron import RuntimeContext

DEFAULT_FIXED_ADVANTAGES: tuple[float, ...] = (-0.866024, 0.866024, 0.866024, -0.866024)


@dataclass
class TrainStepResult:
    """Outputs and telemetry from one Megatron training step."""

    loss: Any
    grad_norm: float
    train_ms: float
    peak_gib: float
    backward_calls: int
    padded_lengths: list[int]


def _resolve_advantage(rank: int, advantage: float | None, fixed_advantages: Sequence[float]) -> float:
    if advantage is not None:
        return float(advantage)
    return float(fixed_advantages[rank % len(fixed_advantages)])


def make_single_batch(
    tokens: Any,
    count: int,
    *,
    rank: int = 0,
    advantage: float | None = None,
    fixed_advantages: Sequence[float] = DEFAULT_FIXED_ADVANTAGES,
    device: Any = "cuda",
) -> dict[str, Any]:
    """Build a single-sequence packed batch dictionary for slime/Megatron."""
    import torch

    adv_val = _resolve_advantage(rank, advantage, fixed_advantages)
    return dict(
        tokens=[tokens],
        total_lengths=[len(tokens)],
        response_lengths=[count],
        loss_masks=[torch.ones(count, device=device, dtype=torch.int)],
        advantages=[torch.full((count,), adv_val, device=device)],
        rollout_mask_sums=[count],
    )


def make_multi_batch(
    token_list: Sequence[Any],
    count: int | Sequence[int],
    *,
    rank: int = 0,
    advantage: float | None = None,
    fixed_advantages: Sequence[float] = DEFAULT_FIXED_ADVANTAGES,
    device: Any = "cuda",
) -> dict[str, Any]:
    """Build a multi-sequence batch dictionary for slime/Megatron training.

    ``count`` may be a single ``int`` (shared response length) or a per-sequence
    ``Sequence[int]`` of response lengths (e.g., from variable-length / continuous-batching
    rollouts).
    """
    import torch

    adv_val = _resolve_advantage(rank, advantage, fixed_advantages)
    tokens_seq = list(token_list)
    if isinstance(count, int):
        counts = [count for _ in tokens_seq]
    else:
        counts = [int(c) for c in count]
        if len(counts) != len(tokens_seq):
            raise ValueError(f"response_lengths count ({len(counts)}) != token_list length ({len(tokens_seq)})")
    return dict(
        tokens=tokens_seq,
        total_lengths=[int(t.numel()) if hasattr(t, "numel") else len(t) for t in tokens_seq],
        response_lengths=counts,
        loss_masks=[torch.ones(c, device=device, dtype=torch.int) for c in counts],
        advantages=[torch.full((c,), adv_val, device=device) for c in counts],
        rollout_mask_sums=counts,
    )


def run_train_step(
    ctx: RuntimeContext,
    step_idx: int,
    seqs: Sequence[Any],
    resp_len: int | Sequence[int],
    *,
    b_global: int | None = None,
    advantage: float | None = None,
    fixed_advantages: Sequence[float] = DEFAULT_FIXED_ADVANTAGES,
    sync_cuda: bool = True,
) -> TrainStepResult:
    """Execute one Megatron training step over ``seqs`` and validate backward/grad invariants."""
    import torch

    seq_list = list(seqs)
    b_local = len(seq_list)
    if b_local < 1:
        raise ValueError("seqs must contain at least one sequence")
    global_batch = b_global if b_global is not None else b_local * ctx.world_size

    ctx.model.train()
    ctx.dsa_bwd_calls.clear()

    t0 = time.perf_counter()
    if b_local == 1:
        single_resp = resp_len if isinstance(resp_len, int) else int(resp_len[0])
        batch = make_single_batch(
            seq_list[0],
            single_resp,
            rank=ctx.rank,
            advantage=advantage,
            fixed_advantages=fixed_advantages,
        )
        micro_batches = [[0]]
    else:
        batch = make_multi_batch(
            seq_list,
            resp_len,
            rank=ctx.rank,
            advantage=advantage,
            fixed_advantages=fixed_advantages,
        )
        micro_batches = [[j] for j in range(b_local)]

    iterator = ctx.data_iterator_cls(batch, micro_batches)
    loss, norm = ctx.sm.train_one_step(
        ctx.args,
        step_idx,
        0,
        [iterator],
        ctx.models,
        ctx.optimizer,
        ctx.scheduler,
        b_local,
        global_batch,
    )
    if sync_cuda and hasattr(torch, "cuda") and hasattr(torch.cuda, "synchronize"):
        torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0
    peak_gib = (
        torch.cuda.max_memory_allocated() / 2**30
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "max_memory_allocated")
        else 0.0
    )

    grad_norm = float(norm)
    assert len(ctx.dsa_bwd_calls) >= 1, f"Expected >=1 DSA backward call, got {ctx.dsa_bwd_calls}"
    assert 0.0 < grad_norm < math.inf, f"Expected finite positive grad_norm, got {grad_norm}"

    return TrainStepResult(
        loss=loss,
        grad_norm=grad_norm,
        train_ms=train_ms,
        peak_gib=peak_gib,
        backward_calls=len(ctx.dsa_bwd_calls),
        padded_lengths=ctx.dsa_bwd_calls.copy(),
    )


__all__ = [
    "DEFAULT_FIXED_ADVANTAGES",
    "TrainStepResult",
    "make_multi_batch",
    "make_single_batch",
    "run_train_step",
]
