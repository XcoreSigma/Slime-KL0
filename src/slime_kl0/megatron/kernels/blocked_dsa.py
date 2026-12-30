# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Deterministic GLM5-next Sparse MLA backward for BF16, 64 heads and one KV group."""

import torch
import triton
import triton.language as tl
from slime_plugins.models.glm5.ops.tilelang_sparse_mla_bwd import postprocess, preprocess

from slime_kl0.megatron.kernels.private_bwd import private_bwd


@triton.jit
def _reduce_in_order(partials, out, n, rows, BLOCK: tl.constexpr):
    # Each program exclusively owns a contiguous segment of dKV.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < n
    total = tl.load(out + pos, mask, other=0.0)
    # Preserve FP32 addition order, including across successive query blocks.
    for i in tl.range(0, rows, num_stages=3, loop_unroll_factor=8):
        total += tl.load(partials + i * n + pos, mask, other=0.0)
    tl.store(out + pos, total, mask)


def validate_indices(indices, kv_len):
    """Synchronous validation for new indexers. GLM pools and tails are disjoint."""
    values = indices.sort(dim=-1).values
    invalid = (values < -1) | (values >= kv_len)
    repeated = (values[..., 1:] == values[..., :-1]) & (values[..., 1:] >= 0)
    if (invalid.any() | repeated.any()).item():
        raise ValueError("Expected -1 padding and unique in-range KV indices per query")


def blocked(
    q,
    kv,
    o,
    do,
    indices,
    lse,
    sm_scale=None,
    is_casual=True,
    return_kernel=False,
    delta=None,
    *,
    block_q=256,
    skip_empty=True,
    check_indices=True,
    atomic_control=False,
    workspace_mib=512,
):
    """Return BF16 dQ and dKV for unbatched Sparse MLA.

    Requires unique valid columns per query, with -1 padding. Keep check_indices
    on for unknown input. workspace_mib caps private FP32 planes only. The
    atomic_control flag selects a nondeterministic baseline for benchmarking.
    """
    s, k = q.size(0), kv.size(0)
    topk = indices.size(-1)
    if not is_casual or return_kernel:
        raise NotImplementedError("Only causal sparse backward is supported")
    if not (s and k and topk and topk % 32 == 0 and isinstance(block_q, int) and block_q > 0):
        raise ValueError("Need positive sizes and a multiple of 32 sparse slots")
    spec = [
        (q, (s, 64, 576), torch.bfloat16),
        (kv, (k, 1, 576), torch.bfloat16),
        (o, (s, 64, 512), torch.bfloat16),
        (do, (s, 64, 512), torch.bfloat16),
        (indices, (s, 1, topk), torch.int32),
        (lse, (s, 64), torch.float32),
    ]
    if delta is not None:
        spec.append((delta, (1, s, 64), torch.float32))
    for t, shape, dtype in spec:
        if (
            t.shape != shape
            or t.dtype != dtype
            or not t.is_contiguous()
            or not t.is_cuda
            or t.device != q.device
        ):
            raise ValueError(
                f"Expected contiguous CUDA {shape} {dtype} on {q.device}, got {t.shape} {t.dtype} {t.device}"
            )
    # The reduction kernel uses signed int32 element offsets.
    if not isinstance(workspace_mib, int) or not 1 <= workspace_mib <= 4096:
        raise ValueError("workspace_mib must be an integer in [1, 4096]")
    width = min(block_q, s, (workspace_mib << 20) // (k * 576 * 4))
    if width == 0:
        raise ValueError("workspace cannot hold even one query partial")
    if check_indices:
        validate_indices(indices, k)
    with torch.cuda.device(q.device):
        if delta is None:
            delta = preprocess(64, 512)(o[None], do[None])
        kernel = private_bwd(64, 512, 64, topk, 1, sm_scale, True, skip_empty, atomic_control)
        active = (
            (indices.view(s, -1, 32) >= 0).any(-1).int() if skip_empty else indices.new_empty((s, topk // 32))
        )
        if atomic_control:
            grad = torch.zeros((1, k, 576), device=q.device, dtype=torch.float32)
            dq = kernel(q[None], kv[None], do[None], indices[None], lse[None], delta, active, grad)
            return dq[0], postprocess(512, 64)(grad.view(1, k, 1, 576))[0]
        workspace = torch.empty((width, k, 576), device=q.device, dtype=torch.float32)
        grad = torch.zeros_like(kv, dtype=torch.float32)
        pieces = []
        for start in range(0, s, width):
            end = min(s, start + width)
            rows = end - start
            tmp = workspace[:rows].zero_()
            part = kernel(
                q[None, start:end],
                kv[None],
                do[None, start:end],
                indices[None, start:end],
                lse[None, start:end],
                delta[:, start:end],
                active[start:end],
                tmp,
            )
            pieces.append(part[0])
            _reduce_in_order[(triton.cdiv(grad.numel(), 128),)](tmp, grad, grad.numel(), rows, BLOCK=128)
        dq = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        return dq, postprocess(512, 64)(grad[None])[0]
