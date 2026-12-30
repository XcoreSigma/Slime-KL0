"""Engine-independent checks. Tensor operations load PyTorch only on demand."""

from .tensors import compare_logits, compare_tensor_logprobs
from .trace import AuditResult, Trace, compare

__all__ = ["AuditResult", "Trace", "compare", "compare_logits", "compare_tensor_logprobs"]
