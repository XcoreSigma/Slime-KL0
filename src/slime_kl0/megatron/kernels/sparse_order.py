# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Use the same score kernel geometry and stable tie order for every causal query."""
import torch
from torch.nn import functional as F

from slime_kl0.megatron.integrations import glm5


def indices(q, keys, weights, positions, size, top):
    assert top % size == 0 and len(q) <= 128
    groups = len(keys)
    width = (top + size - 1 + 63) // 64 * 64
    out = torch.full((len(q), 1, width), -1, dtype=torch.int32, device=q.device)
    offsets = torch.arange(size, device=q.device)
    complete = positions // size
    if groups:
        # Compute the same 128-query x 128-group GEMM tiles for prefill and decode.
        query = F.pad(q.float(), (0, 0, 0, 0, 0, 128 - len(q)))
        weight = F.pad(weights.float(), (0, 0, 0, 128 - len(q)))
        parts = []
        for key in keys.split(128):
            padded = F.pad(key.float(), (0, 0, 0, 128 - len(key)))
            dot = torch.einsum("qhd,gd->qhg", query, padded).relu_()
            scores = (dot * weight.unsqueeze(-1)).sum(1)
            parts.append(scores[: len(q), : len(key)])
        scores = torch.cat(parts, dim=1)
        scores.masked_fill_(torch.arange(groups, device=q.device)[None] >= complete[:, None], -torch.inf)
        keep = min(top // size, groups)
        selected = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep]
        expanded = selected.unsqueeze(-1) * size + offsets
        expanded.masked_fill_((selected >= complete[:, None]).unsqueeze(-1), -1)
        out[:, 0, : keep * size] = expanded.flatten(1).int()
    tail = complete[:, None] * size + offsets[:-1]
    out[:, 0, top : top + size - 1] = torch.where(tail < positions[:, None], tail, -1).int()
    return out


@torch.no_grad()
def full(q, k, weights, gates, ape, cu_seqlens, topk, pool_size, *, query_start=0):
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
        for j in range(lo, hi, 128):
            r = min(j + 128, hi)
            pos = torch.arange(j + 1, r + 1, device=q.device) + query_start - start
            ix = indices(q[j:r], pooled, weights[j:r], pos, pool_size, topk)
            if start:
                ix = torch.where(ix >= 0, ix + start, -1)
            outputs.append(ix)
    return torch.cat(outputs)


def install():
    attention = glm5.get_glm5_attention_module()
    originals = ((attention, "pooled_indexer_topk", attention.pooled_indexer_topk),)
    attention.pooled_indexer_topk = full
    return originals
