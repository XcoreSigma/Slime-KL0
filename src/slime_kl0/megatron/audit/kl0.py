# Modified for Slime-KL0.
"""Strict KL0 logprob/logit comparison, distributed reduction, and training audit observer."""
from __future__ import annotations

from typing import Any, Callable

from slime_kl0.audit.distributed import merge_kl0_rep_stats, reduce_kl0_stats
from slime_kl0.audit.tensors import bits_diff, compare_logits, compare_tensor_logprobs

__all__ = [
    "TrainingAuditObserver", "bits_diff", "compare_logits", "compare_logprobs",
    "merge_kl0_rep_stats", "reduce_kl0_stats",
]


def compare_logprobs(sampler_lp, trainer_lp) -> dict[str, Any]:
    """Expose the shared audit result in the standalone benchmark schema."""
    result = compare_tensor_logprobs(sampler_lp, trainer_lp)
    return dict(
        bit_diffs=result.bit_diffs,
        total_positions=result.positions,
        max_abs_lp_diff=result.max_abs,
        mean_abs_lp_diff=float((trainer_lp - sampler_lp).abs().mean().item()),
    )


class TrainingAuditObserver:
    """Reversible observer capturing trainer logprobs, optional logits, and pre-step main_grad digests.

    Shared by both ``slime_kl0.megatron.training.trainer`` and ``slime_kl0.megatron.bench.e2e``.
    """

    def __init__(
        self,
        loss_module: Any,
        *,
        optimizer: Any = None,
        model: Any = None,
        snapshot_fn: Callable[[Any], dict[str, str]] | None = None,
        extract_logit_rows: Callable[[Any, dict[str, Any]], Any] | None = None,
        capture_grads: bool = False,
        capturing: bool = True,
    ):
        self.loss_module = loss_module
        self.optimizer = optimizer
        self.model = model
        self.snapshot_fn = snapshot_fn
        self.extract_logit_rows = extract_logit_rows
        self.capture_grads = capture_grads
        self.capturing = capturing

        self._orig_get_lp = None
        self._orig_step = None
        self._installed = False

        self.logprobs: list[Any] = []
        self.logit_rows: list[Any] = []
        self.grad_snapshot: dict[str, str] | None = None

    def reset(self) -> None:
        self.logprobs.clear()
        self.logit_rows.clear()
        self.grad_snapshot = None

    def set_capturing(self, enabled: bool) -> None:
        self.capturing = bool(enabled)

    def install(self) -> "TrainingAuditObserver":
        if self._installed:
            return self

        # Pre-validate all dependencies and target attributes before mutating anything.
        orig_lp = getattr(self.loss_module, "get_log_probs_and_entropy")
        if not callable(orig_lp):
            raise TypeError("loss_module.get_log_probs_and_entropy must be callable")

        orig_step = None
        if self.capture_grads:
            if self.optimizer is None or self.model is None or self.snapshot_fn is None:
                raise ValueError("capture_grads=True requires optimizer, model, and snapshot_fn")
            orig_step = getattr(self.optimizer, "step")
            if not callable(orig_step):
                raise TypeError("optimizer.step must be callable")

        def _observing_get_lp(logits, **kw):
            if self.capturing and self.extract_logit_rows is not None:
                row_slice = self.extract_logit_rows(logits, kw)
                if row_slice is not None:
                    self.logit_rows.append(row_slice.detach().float().clone())
            out = orig_lp(logits, **kw)
            if self.capturing:
                for lp_t in out[1]["log_probs"]:
                    self.logprobs.append(lp_t.detach().float().clone().flatten())
            return out

        def _before_update(*args, **kw):
            if self.capturing:
                self.grad_snapshot = self.snapshot_fn(
                    (k, p.main_grad) for k, p in self.model.named_parameters() if p.requires_grad
                )
            return orig_step(*args, **kw)

        attempted_loss = False
        attempted_opt = False
        try:
            attempted_loss = True
            self.loss_module.get_log_probs_and_entropy = _observing_get_lp
            if self.capture_grads:
                attempted_opt = True
                self.optimizer.step = _before_update
        except Exception:
            if attempted_opt and self.optimizer is not None:
                try:
                    self.optimizer.step = orig_step
                except Exception:
                    pass
            if attempted_loss:
                try:
                    self.loss_module.get_log_probs_and_entropy = orig_lp
                except Exception:
                    pass
            self._orig_get_lp = None
            self._orig_step = None
            self._installed = False
            raise

        self._orig_get_lp = orig_lp
        self._orig_step = orig_step
        self._installed = True
        return self

    def uninstall(self) -> None:
        if not self._installed:
            return
        if self._orig_get_lp is not None:
            self.loss_module.get_log_probs_and_entropy = self._orig_get_lp
            self._orig_get_lp = None
        if self._orig_step is not None and self.optimizer is not None:
            self.optimizer.step = self._orig_step
            self._orig_step = None
        self._installed = False

    def __enter__(self) -> "TrainingAuditObserver":
        return self.install()

    def __exit__(self, *exc) -> None:
        self.uninstall()
