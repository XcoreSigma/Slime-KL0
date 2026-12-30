"""Batch-size-invariant deterministic Triton logprob (+ entropy) kernel for TP=1.

Every row ``r`` executes the exact same fixed ``BLOCK_V`` reduction tree
regardless of ``N`` (number of rows), guaranteeing bit-exact KL0 between
single-token rollout (``N=1``) and long-response / large-batch training
(``N=16..8192``) in a single kernel launch instead of an ``N``-step Python loop.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _det_logprob_fwd_kernel(
        logits_ptr,
        target_ptr,
        lse_ptr,
        logp_ptr,
        ent_ptr,
        stride_row,
        V,
        WITH_ENTROPY: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_ptr = logits_ptr + row * stride_row

        # Pass 1: exact row-wise max with fixed block layout.
        max_acc = tl.full((BLOCK_V,), float("-inf"), dtype=tl.float32)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            vals = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
            max_acc = tl.maximum(max_acc, vals)
        row_max = tl.max(max_acc, axis=0)

        # Pass 2: fixed-order sum(exp(x - row_max)) and optional sum(exp * (x - row_max)).
        sum_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        ent_acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            vals = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
            shifted = tl.where(mask, vals - row_max, 0.0)
            e = tl.where(mask, tl.exp(shifted), 0.0)
            sum_acc += e
            if WITH_ENTROPY:
                ent_acc += e * shifted

        sum_exp = tl.sum(sum_acc, axis=0)
        log_sum_exp = tl.log(sum_exp)
        lse = row_max + log_sum_exp
        tl.store(lse_ptr + row, lse)

        tgt = tl.load(target_ptr + row)
        tgt_val = tl.load(row_ptr + tgt).to(tl.float32)
        tl.store(logp_ptr + row, tgt_val - lse)

        if WITH_ENTROPY:
            # H = log(sum_exp) - sum(softmax * (x - row_max))
            sum_e_shifted = tl.sum(ent_acc, axis=0)
            ent = log_sum_exp - sum_e_shifted / sum_exp
            tl.store(ent_ptr + row, ent)

    @triton.jit
    def _det_logprob_bwd_kernel(
        logits_ptr,
        target_ptr,
        lse_ptr,
        grad_lp_ptr,
        grad_ent_ptr,
        ent_ptr,
        grad_out_ptr,
        stride_in,
        stride_out,
        V,
        WITH_ENT_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < V

        x = tl.load(logits_ptr + row * stride_in + cols, mask=mask, other=0.0).to(tl.float32)
        lse = tl.load(lse_ptr + row).to(tl.float32)
        tgt = tl.load(target_ptr + row)
        glp = tl.load(grad_lp_ptr + row).to(tl.float32)

        log_p = x - lse
        p = tl.exp(log_p)
        is_tgt = cols == tgt
        grad = glp * (tl.where(is_tgt, 1.0, 0.0) - p)

        if WITH_ENT_GRAD:
            gent = tl.load(grad_ent_ptr + row).to(tl.float32)
            ent = tl.load(ent_ptr + row).to(tl.float32)
            # dH/dx_j = -p_j * (log_p_j + H)
            grad += gent * (-p * (log_p + ent))

        tl.store(grad_out_ptr + row * stride_out + cols, grad, mask=mask)


class _DetRowLogProbEntropy(torch.autograd.Function):
    BLOCK_V = 4096

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        target: torch.Tensor,
        with_entropy: bool,
        with_entropy_grad: bool,
    ):
        assert triton is not None, "Triton is required for det_logprob"
        logits_f = logits.float().contiguous()
        target_1d = target.reshape(-1).contiguous()
        N, V = logits_f.shape
        assert target_1d.shape == (N,)

        lse = torch.empty((N,), dtype=torch.float32, device=logits_f.device)
        logp = torch.empty((N,), dtype=torch.float32, device=logits_f.device)
        ent = torch.empty((N,), dtype=torch.float32, device=logits_f.device) if with_entropy else torch.empty((0,), dtype=torch.float32, device=logits_f.device)

        if N > 0:
            _det_logprob_fwd_kernel[(N,)](
                logits_f,
                target_1d,
                lse,
                logp,
                ent,
                logits_f.stride(0),
                V,
                WITH_ENTROPY=with_entropy,
                BLOCK_V=_DetRowLogProbEntropy.BLOCK_V,
                num_warps=8,
            )

        with_ent_grad = with_entropy and with_entropy_grad
        if not with_ent_grad:
            ctx.mark_non_differentiable(ent)
        ctx.with_ent_grad = with_ent_grad
        ctx.in_dtype = logits.dtype
        ctx.save_for_backward(logits_f, target_1d, lse, ent)
        return logp.unsqueeze(-1), ent

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor, grad_ent: torch.Tensor | None):
        logits_f, target_1d, lse, ent = ctx.saved_tensors
        N, V = logits_f.shape
        grad_out = torch.empty_like(logits_f)
        if N > 0:
            glp = grad_logp.reshape(N).float().contiguous()
            with_ent_grad = ctx.with_ent_grad and grad_ent is not None and grad_ent.numel() > 0
            gent = grad_ent.reshape(N).float().contiguous() if with_ent_grad else glp
            grid = (N, triton.cdiv(V, _DetRowLogProbEntropy.BLOCK_V))
            _det_logprob_bwd_kernel[grid](
                logits_f,
                target_1d,
                lse,
                glp,
                gent,
                ent,
                grad_out,
                logits_f.stride(0),
                grad_out.stride(0),
                V,
                WITH_ENT_GRAD=with_ent_grad,
                BLOCK_V=_DetRowLogProbEntropy.BLOCK_V,
                num_warps=8,
            )
        if ctx.in_dtype != torch.float32:
            grad_out = grad_out.to(ctx.in_dtype)
        return grad_out, None, None, None


def calculate_log_probs_and_entropy(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    tp_group,
    with_entropy: bool = False,
    with_entropy_grad: bool = True,
    chunk_size: int = -1,
    log_prob_keep_mask: torch.Tensor | None = None,
):
    """Drop-in TP=1 deterministic replacement for slime.utils.ppo_utils.calculate_log_probs_and_entropy."""
    assert log_prob_keep_mask is None
    if tp_group is not None and hasattr(tp_group, "size"):
        assert tp_group.size() == 1, "det_logprob currently supports TP=1"
    logp, ent = _DetRowLogProbEntropy.apply(logits, tokens, with_entropy, with_entropy_grad)
    return logp, (ent if with_entropy else None)
