# Modified for Slime-KL0.
"""Device-side comparisons for already aligned, unpadded observations."""

from .trace import AuditResult


def bits_diff(x, y) -> int:
    """Count unequal bytes, for internal cache diagnostics only."""
    import torch

    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("cache tensor shape or dtype mismatch")
    return int((x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).sum())


def _validate(left, right):
    import torch

    if left.shape != right.shape or not left.numel():
        raise ValueError("expected matching non-empty tensor shapes")
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("expected FP32 observations")
    if not (torch.isfinite(left).all() & torch.isfinite(right).all()).item():
        raise ValueError("non-finite observations")


def compare_tensor_logprobs(rollout, training) -> AuditResult:
    """Return the same response-relative metrics as the CPU trace comparator."""
    import torch

    _validate(rollout, training)
    left, right = (t.contiguous().view(-1) for t in (rollout, training))
    mismatch = left.view(torch.int32) != right.view(torch.int32)
    count = int(mismatch.sum().item())
    first = int(mismatch.to(torch.int32).argmax().item()) if count else None
    error = (left.double() - right.double()).abs().max().item() if count else 0.0
    return AuditResult(left.numel(), count, error, first)


def compare_logits(sampler_rows, trainer_rows):
    """Count FP32 logit mismatches and compute FP64 KL(rollout || replay)."""
    import torch

    _validate(sampler_rows, trainer_rows)
    if sampler_rows.ndim != 2:
        raise ValueError("expected [positions, vocabulary] logits")
    left, right = sampler_rows.contiguous(), trainer_rows.contiguous()
    lp = left.double().log_softmax(-1)
    lq = right.double().log_softmax(-1)
    return {
        "logit_mismatches": int((right.view(torch.int32) != left.view(torch.int32)).sum().item()),
        "max_logit_diff": float((right - left).abs().max().item()),
        "kl_per_position": (lp.exp() * (lp - lq)).sum(-1).tolist(),
    }
