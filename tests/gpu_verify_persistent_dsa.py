# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Standalone GPU verification for Persistent CTA Sparse MLA backward.

Run inside a GPU container with PyTorch, Triton, TileLang, and slime_plugins:
    CUDA_VISIBLE_DEVICES=0 python tests/gpu_verify_persistent_dsa.py
"""
import hashlib
import torch

from slime_kl0.megatron.kernels.blocked_dsa import blocked
from slime_kl0.megatron.kernels.persistent_dsa import persistent


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verify_synthetic():
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(42)

    s, k, topk = 129, 256, 64
    q = torch.randn((s, 64, 576), device=device, dtype=torch.bfloat16, generator=gen)
    kv = torch.randn((k, 1, 576), device=device, dtype=torch.bfloat16, generator=gen)
    o = torch.randn((s, 64, 512), device=device, dtype=torch.bfloat16, generator=gen)
    do = torch.randn((s, 64, 512), device=device, dtype=torch.bfloat16, generator=gen)
    lse = torch.randn((s, 64), device=device, dtype=torch.float32, generator=gen)

    base = torch.arange(topk, device=device, dtype=torch.int32).unsqueeze(0).expand(s, -1).clone()
    indices = base.unsqueeze(1).contiguous()
    case = dict(q=q, kv=kv, o=o, do=do, indices=indices, lse=lse)

    ref_dq, ref_dkv = blocked(**case, block_q=1)
    for ctas in (1, 7, 64, 132):
        out1 = persistent(**case, ctas=ctas)
        out2 = persistent(**case, ctas=ctas)
        assert _digest(out1) == _digest(out2), f"Non-deterministic repeat for ctas={ctas}"
        assert torch.equal(out1[0], ref_dq), f"dQ mismatch for ctas={ctas}"
        rel_l2 = (out1[1].float() - ref_dkv.float()).norm() / (ref_dkv.float().norm() + 1e-12)
        assert rel_l2 < 1e-3, f"dKV rel_l2 too high: {rel_l2}"
        if ctas in (1, 132):
            assert torch.equal(out1[1], ref_dkv), f"Expected exact match for ctas={ctas}"

    for invalid in ([-1, -2], [1, 1], [0, k]):
        bad = indices.clone()
        bad[0, 0, :2] = bad.new_tensor(invalid)
        try:
            persistent(**dict(case, indices=bad))
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for invalid indices {invalid}")

    print("PASS GPU Persistent CTA Sparse MLA backward verification")


if __name__ == "__main__":
    verify_synthetic()
