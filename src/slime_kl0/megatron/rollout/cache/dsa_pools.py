# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Single live sequence, absolute positions. Only pool newly completed DSA groups."""
from __future__ import annotations

import torch

from slime_kl0.megatron.audit.kl0 import bits_diff
from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations import glm5


def select(cache, p, end, capacity):
    idx = cache.layer.indexer
    size, top = idx.pool_size, idx.topk
    assert top % size == 0 and end == cache.length + 1
    count, tail = divmod(end, size)
    k = p["ik"]
    device = k.device
    done = cache.record.get("pools", 0)
    if count > done:
        span = slice(done * size, count * size)
        keys = k[span].view(count - done, size, -1)
        gates = p["gates"][span].float().view(count - done, size, -1)
        weight = (gates + idx.index_kpool_compress_ape.float()).softmax(1)
        new = (keys.float() * weight).sum(1).to(k.dtype)
        if "pool" not in cache.data or len(cache.data["pool"]) < count:
            buf = new.new_empty((capacity // size, new.shape[-1]))
            if done:
                buf[:done].copy_(cache.data["pool"][:done])
            cache.data["pool"] = buf
        cache.data["pool"][done:count].copy_(new)
        cache.record["pools"] = count
    active_topk = glm5.get_pooled_indexer_topk()
    if parse_bool_env("STABLE_IX", True):
        keys = cache.data["pool"][:count] if count else k[:0]
        pos = torch.tensor([end], device=device)
        if getattr(active_topk, "__name__", "") == "triton_pooled_indexer_topk":
            from slime_kl0.megatron.kernels.fast_dsa import select_indices_from_scores, triton_indexer_scores

            if count:
                scores = triton_indexer_scores(
                    p["iq"][:1].unsqueeze(0),
                    keys.unsqueeze(0),
                    p["weights"][:1].unsqueeze(0),
                    count,
                )[0]
            else:
                scores = torch.empty((1, 0), dtype=torch.float32, device=device)
            out = select_indices_from_scores(scores, pos, size, top)
        else:
            from slime_kl0.megatron.kernels.sparse_order import indices

            out = indices(p["iq"][:1], keys, p["weights"][:1], pos, size, top)
    else:
        width = (top + size - 1 + 63) // 64 * 64
        out = torch.full((1, 1, width), -1, dtype=torch.int32, device=device)
        offsets = torch.arange(size, device=device)
        if count:
            keys = cache.data["pool"][:count]
            scores = torch.einsum("qhd,gd->qhg", p["iq"][:1].float(), keys.float()).relu_()
            scores = (scores * p["weights"][:1].float().unsqueeze(-1)).sum(1)
            keep = min(count, top // size)
            selected = scores.topk(keep, dim=-1).indices
            out[0, 0, : keep * size] = (selected.unsqueeze(-1) * size + offsets).flatten()
        if tail:
            out[0, 0, top : top + tail] = count * size + offsets[:tail]
    if parse_bool_env("CHECK_POOLS", False):
        other = active_topk(
            p["iq"][:1],
            k,
            p["weights"][:1],
            p["gates"],
            idx.index_kpool_compress_ape,
            out.new_tensor([0, end]),
            top,
            size,
            query_start=end - 1,
        )
        assert bits_diff(out, other) == 0, end
        cache.record["pool_checks"] = cache.record.get("pool_checks", 0) + 1
    return out
