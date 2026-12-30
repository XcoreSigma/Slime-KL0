# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Preserve the untiled training projection shapes for requests with a known response budget.

Alternative to two-sided mhc_tiles + router_tiles: pads only during decode to match the
training sequence padded length, preserving the original untiled training trajectory.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F

from slime_kl0.megatron.determinism import mhc_tiles

target: ContextVar[int | None] = ContextVar("target", default=None)


@contextmanager
def request(total: int):
    key = target.set((total + 127) // 128 * 128)
    try:
        yield
    finally:
        target.reset(key)


def install(model):
    def match(x, op):
        rows = target.get()
        if model.training or rows is None or len(x) == rows:
            return op(x)
        assert not torch.is_grad_enabled() and len(x) < rows
        padded = F.pad(x, (0, 0) * (x.ndim - 1) + (0, rows - len(x)))
        return op(padded)[: len(x)]

    mhc_tiles.project = lambda x, w: match(x, lambda t: F.linear(t, w))
    mhc_tiles.install()
    routers = [mod for k, mod in model.named_modules() if k.endswith(".mlp.router")]
    assert len(routers) >= 1, "Expected at least one MoE router module"
    for router in routers:
        gate = router.gating
        router.gating = (lambda g: (lambda x: match(x, g)))(gate)
