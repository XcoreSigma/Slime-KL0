# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""GLM-5 / GLM-5.3-Flash upstream model and operator adapters."""
from __future__ import annotations

from typing import Any, Callable


def get_sparse_mla_module():
    from slime_plugins.models.glm5.ops import sparse_mla

    return sparse_mla


def get_glm5_attention_module():
    from slime_plugins.models.glm5_next import attention

    return attention


def get_glm5_layer_module():
    from slime_plugins.models.glm5_next import glm5_next

    return glm5_next


def get_glm5_ops_module():
    from slime_plugins.models.glm5_next import ops

    return ops


def get_pooled_indexer_topk():
    """Return the currently active ``pooled_indexer_topk`` callable on GLM-5 attention."""
    return get_glm5_attention_module().pooled_indexer_topk


def unwrap_gpt_model(model: Any) -> Any:
    """Unwrap DDP / wrapper containers down to the underlying Megatron GPTModel."""
    cur = model
    while True:
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "language_model"):
            cur = cur.language_model
        else:
            return cur


def iter_dsa_layers(model: Any) -> list[tuple[str, Any]]:
    """Return all ``(name, module)`` pairs matching ``NopeDSAttention``."""
    attention = get_glm5_attention_module()
    cls = attention.NopeDSAttention
    return [(k, m) for k, m in model.named_modules() if isinstance(m, cls)]


def iter_kda_layers(model: Any) -> list[tuple[str, Any]]:
    """Return all ``(name, module)`` pairs matching ``KimiDeltaAttention``."""
    attention = get_glm5_attention_module()
    cls = attention.KimiDeltaAttention
    return [(k, m) for k, m in model.named_modules() if isinstance(m, cls)]


def rebind_sparse_mla_bwd(
    new_kernel: Callable[..., Any],
    *,
    sparse_mla_module: Any = None,
) -> tuple[Any, Callable[[], None]]:
    """Install ``new_kernel`` on ``sparse_mla.sparse_mla_bwd`` while preserving any observer.

    Returns ``(original_kernel, restore_fn)``.
    """
    mod = sparse_mla_module if sparse_mla_module is not None else get_sparse_mla_module()
    existing_bwd = getattr(mod, "sparse_mla_bwd", None)
    unwrap = getattr(existing_bwd, "_slime_kl0_unwrap", None)
    orig_kernel = unwrap() if callable(unwrap) else existing_bwd
    rebind = getattr(existing_bwd, "_slime_kl0_rebind", None)
    if callable(rebind):
        rebind(new_kernel)
    else:
        mod.sparse_mla_bwd = new_kernel

    def _restore() -> None:
        cur = getattr(mod, "sparse_mla_bwd", None)
        cur_rebind = getattr(cur, "_slime_kl0_rebind", None)
        if callable(cur_rebind):
            cur_rebind(orig_kernel)
        else:
            mod.sparse_mla_bwd = orig_kernel

    return orig_kernel, _restore


def attach_dsa_bwd_observer(ctx: Any, *, sparse_mla_module: Any = None):
    """Wrap active ``sparse_mla.sparse_mla_bwd`` to record call lengths in ``ctx.dsa_bwd_calls``.

    Idempotent: unwraps any previous observer installed by this helper so repeated calls or
    subsequent ``install_kl0()`` kernel replacements never lose observation or double-count.
    """
    mod = sparse_mla_module if sparse_mla_module is not None else get_sparse_mla_module()
    current = mod.sparse_mla_bwd
    unwrap = getattr(current, "_slime_kl0_unwrap", None)
    if callable(unwrap):
        current = unwrap()

    ctx.dsa_bwd_kernel = current

    def _observe(q, *a, **kw):
        ctx.dsa_bwd_calls.append(q.shape[0])
        return ctx.dsa_bwd_kernel(q, *a, **kw)

    def _rebind(new_kernel):
        ctx.dsa_bwd_kernel = new_kernel
        return _observe

    _observe._slime_kl0_observer_ctx = ctx
    _observe._slime_kl0_rebind = _rebind
    _observe._slime_kl0_unwrap = lambda: ctx.dsa_bwd_kernel

    mod.sparse_mla_bwd = _observe
    print("KERNEL", ctx.rank, current.__module__, getattr(current, "__name__", repr(current)), flush=True)
    return _observe
