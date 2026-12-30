# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Deterministic, batch/length-invariant Triton pooled-indexer score kernel for GLM-5.3-Flash DSA.

Every (query, group_block) tile computes the exact same FP32 IEEE ``tl.dot([H, D], [D, BLOCK_G])``
regardless of batch size ``B``, query count ``M``, or total pool count ``G``. This guarantees
100% bit-exact index selection across prefill, batched decode, and training in a single kernel launch.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from slime_kl0.megatron.integrations import glm5


@triton.jit
def _indexer_scores_kernel(
    q_ptr,          # [B, M, H, D] bf16 or fp32
    k_ptr,          # [B, K_stride_b, D] bf16 or fp32
    w_ptr,          # [B, M, H] fp32
    out_ptr,        # [B, M, G] fp32
    M,
    G,
    stride_qb, stride_qm, stride_qh, stride_qd,
    stride_kb, stride_kg, stride_kd,
    stride_wb, stride_wm, stride_wh,
    stride_ob, stride_om, stride_og,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    bm = tl.program_id(0)
    bg = tl.program_id(1)
    b = bm // M
    m = bm % M

    g_offs = bg * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = g_offs < G
    h_offs = tl.arange(0, H)
    d_offs = tl.arange(0, D)

    q_ptrs = q_ptr + b * stride_qb + m * stride_qm + h_offs[:, None] * stride_qh + d_offs[None, :] * stride_qd
    q = tl.load(q_ptrs).to(tl.float32)

    k_ptrs = k_ptr + b * stride_kb + g_offs[:, None] * stride_kg + d_offs[None, :] * stride_kd
    k = tl.load(k_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32)

    w_ptrs = w_ptr + b * stride_wb + m * stride_wm + h_offs * stride_wh
    w = tl.load(w_ptrs).to(tl.float32)

    dot = tl.dot(q, tl.trans(k), input_precision="ieee")
    dot = tl.maximum(dot, 0.0)
    scores = tl.sum(dot * w[:, None], axis=0)

    out_ptrs = out_ptr + b * stride_ob + m * stride_om + g_offs * stride_og
    tl.store(out_ptrs, scores, mask=g_mask)


def triton_indexer_scores(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, groups: int) -> torch.Tensor:
    """Compute indexer scores for ``q: [B, M, H, D]``, ``k: [B, >=G, D]``, ``weights: [B, M, H]``.

    Returns ``scores: [B, M, groups]`` in FP32. Bit-exact across any ``(B, M, groups)``.
    """
    assert q.ndim == 4 and k.ndim == 3 and weights.ndim == 3
    B, M, H, D = q.shape
    assert k.shape[0] == B and k.shape[1] >= groups and k.shape[2] == D
    assert weights.shape == (B, M, H)
    assert H == 32 and D == 128

    out = torch.empty((B, M, groups), dtype=torch.float32, device=q.device)
    if groups == 0 or M == 0 or B == 0:
        return out

    BLOCK_G = 64
    grid = (B * M, triton.cdiv(groups, BLOCK_G))
    _indexer_scores_kernel[grid](
        q, k, weights, out,
        M, groups,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2),
        weights.stride(0), weights.stride(1), weights.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        H=H, D=D, BLOCK_G=BLOCK_G,
    )
    return out


def select_indices_from_scores(
    scores: torch.Tensor,       # [N, G] fp32 (mutated in-place for causal mask)
    positions: torch.Tensor,    # [N] int64 (1-based sequence lengths)
    pool_size: int,
    topk: int,
) -> torch.Tensor:
    """Stable causal top-k pool expansion -> ``[N, 1, width]`` int32."""
    assert topk % pool_size == 0
    N, groups = scores.shape
    dev = scores.device
    width = (topk + pool_size - 1 + 63) // 64 * 64
    out = torch.full((N, 1, width), -1, dtype=torch.int32, device=dev)
    offsets = torch.arange(pool_size, device=dev)
    complete = positions // pool_size
    if groups:
        scores.masked_fill_(torch.arange(groups, device=dev)[None] >= complete[:, None], -torch.inf)
        keep = min(topk // pool_size, groups)
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep]
        expanded = selected.unsqueeze(-1) * pool_size + offsets
        expanded.masked_fill_((selected >= complete[:, None]).unsqueeze(-1), -1)
        out[:, 0, : keep * pool_size] = expanded.flatten(1).int()
    tail = complete[:, None] * pool_size + offsets[:-1]
    out[:, 0, topk : topk + pool_size - 1] = torch.where(tail < positions[:, None], tail, -1).int()
    return out


@torch.no_grad()
def triton_pooled_indexer_topk(q, k, weights, gates, ape, cu_seqlens, topk, pool_size, *, query_start=0):
    """Drop-in replacement for ``sparse_order.full`` using bit-exact Triton indexer scores."""
    cu = cu_seqlens.tolist()
    outputs = []
    for start, end in zip(cu, cu[1:]):
        lo = max(start - query_start, 0)
        hi = min(end - query_start, len(q))
        if lo >= hi:
            continue
        n = (end - start) // pool_size
        if n:
            keys = k[start : start + n * pool_size].view(n, pool_size, -1)
            logits = gates[start : start + n * pool_size].float().view(n, pool_size, -1)
            pooled = (keys.float() * (logits + ape.float()).softmax(1)).sum(1).to(k.dtype)
        else:
            pooled = k[:0]

        q_seg = q[lo:hi]
        w_seg = weights[lo:hi]
        pos = torch.arange(lo + 1, hi + 1, device=q.device) + query_start - start
        if n:
            scores = triton_indexer_scores(
                q_seg.unsqueeze(0), pooled.unsqueeze(0), w_seg.unsqueeze(0), n
            )[0]
        else:
            scores = torch.empty((hi - lo, 0), dtype=torch.float32, device=q.device)
        ix = select_indices_from_scores(scores, pos, pool_size, topk)
        if start:
            ix = torch.where(ix >= 0, ix + start, -1)
        outputs.append(ix)
    return torch.cat(outputs, dim=0)


def install():
    attention = glm5.get_glm5_attention_module()
    originals = ((attention, "pooled_indexer_topk", attention.pooled_indexer_topk),)
    attention.pooled_indexer_topk = triton_pooled_indexer_topk
    return originals
