# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Fixed grid-stride Sparse MLA backward. Workspace is per CTA, not per token."""

import torch
import triton
from slime_plugins.models.glm5.ops.tilelang_sparse_mla_bwd import postprocess, preprocess

from slime_kl0.megatron.kernels.blocked_dsa import _reduce_in_order, validate_indices
from slime_kl0.megatron.kernels.persistent_bwd import persistent_bwd


def persistent(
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
    ctas=132,
    threads=512,
    skip_empty=True,
    check_indices=True,
    workspace_mib=1200,
):
    """Return BF16 dQ and dKV for unbatched Sparse MLA.

    Requires unique valid columns per query, with -1 padding. Keep check_indices
    on for unknown input. Each plane costs K * 576 * 4 bytes. The effective
    CTA count is capped by token count and workspace. Changing that count
    changes the FP32 sum order and can change the returned BF16 dKV.
    """
    if threads not in (128, 256, 512):
        raise ValueError("threads must be 128, 256 or 512")
    s, k = q.size(0), kv.size(0)
    topk = indices.size(-1)
    if not is_casual or return_kernel:
        raise NotImplementedError("Only causal sparse backward is supported")
    if not (s and k and topk and topk % 32 == 0 and isinstance(ctas, int) and ctas > 0):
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
    width = min(ctas, s, (workspace_mib << 20) // (k * 576 * 4))
    if width == 0:
        raise ValueError("workspace cannot hold even one CTA plane")
    if check_indices:
        validate_indices(indices, k)
    with torch.cuda.device(q.device):
        if delta is None:
            delta = preprocess(64, 512)(o[None], do[None])
        kernel = persistent_bwd(64, 512, 64, topk, 1, sm_scale, True, skip_empty, threads=threads)
        active = (
            (indices.view(s, -1, 32) >= 0).any(-1).int() if skip_empty else indices.new_empty((s, topk // 32))
        )
        planes = torch.zeros((width, k, 576), device=q.device, dtype=torch.float32)
        dq = kernel(q[None], kv[None], do[None], indices[None], lse[None], delta, active, planes)
        grad = torch.zeros_like(kv, dtype=torch.float32)
        _reduce_in_order[(triton.cdiv(grad.numel(), 128),)](planes, grad, grad.numel(), width, BLOCK=128)
        return dq[0], postprocess(512, 64)(grad[None])[0]
