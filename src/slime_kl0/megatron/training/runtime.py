# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Distributed runtime initialization with default deterministic DSA backward resolution."""
from __future__ import annotations

from typing import Any, Callable

from slime_kl0.megatron.integrations.glm5 import attach_dsa_bwd_observer
from slime_kl0.megatron.integrations.megatron import RuntimeContext, init_runtime as _init_megatron_runtime


def default_dsa_bwd_resolver(mode: str):
    """Resolve deterministic DSA backward kernel by backend name."""
    if mode == "persistent":
        from slime_kl0.megatron.kernels.persistent_dsa import persistent

        return persistent
    if mode == "blocked":
        from slime_kl0.megatron.kernels.blocked_dsa import blocked

        return blocked
    raise ValueError(f"Unsupported deterministic DSA backward mode: {mode!r}")


def init_runtime(
    *,
    dsa_backend: str | None = None,
    mem_fraction: float | None = None,
    install_dsa_bwd: bool = True,
    require_deterministic: bool = True,
    dsa_bwd_resolver: Callable[[str], Any] | None = None,
) -> RuntimeContext:
    """Initialize Megatron/slime distributed runtime with deterministic DSA backward support."""
    resolver = dsa_bwd_resolver if dsa_bwd_resolver is not None else default_dsa_bwd_resolver
    return _init_megatron_runtime(
        dsa_backend=dsa_backend,
        mem_fraction=mem_fraction,
        install_dsa_bwd=install_dsa_bwd,
        require_deterministic=require_deterministic,
        dsa_bwd_resolver=resolver if install_dsa_bwd else None,
    )


__all__ = ["RuntimeContext", "attach_dsa_bwd_observer", "default_dsa_bwd_resolver", "init_runtime"]
