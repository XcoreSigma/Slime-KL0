# Modified for Slime-KL0.
"""Pin FLA Triton autotune configs to reduction-invariant choices for strict KL0.

Why this is required:
  FLA's ``l2norm_fwd_kernel`` / ``l2norm_bwd_kernel`` and
  ``layer_norm_gated_fwd_kernel`` / ``layer_norm_gated_bwd_kernel`` include a
  sequence-length bucket ``NB = cdiv(T, 2048 * 32)`` in their Triton autotuner
  ``key``. Consequently, decode (``NB=1``), prefill (``NB=2``), and training
  (``NB>=3``) autotune independently.

  On H200 (Triton 3.x), configs whose row-reduction parallelism reaches
  ``num_warps * 32 // BT >= 32`` threads/row — specifically ``(BT=8, num_warps=8)``,
  ``(BT=8, num_warps=16)``, and ``(BT=16, num_warps=16)`` in ``l2norm`` and
  ``(BT=16, num_warps=16)`` in ``layer_norm_gated`` — change the FP32
  ``tl.sum(..., axis=1)`` reduction tree order by 1 BF16 ULP compared to the
  ``<= 16`` threads/row configs. On a cold cache (or poisoned shared disk cache),
  decode (``NB=1``) timing noise can select one of those configs while training
  (``NB>=3``) selects a ``<= 16`` threads/row config, breaking strict KL0 in both
  ``piecewise_graph`` and ``batched_eager`` (across ``rep=0`` and ``rep=1``).

  Additionally, KDA forward/backward kernels, GLA output projection, and
  ``fla.ops.utils.cumsum.chunk_local_cumsum_vector_kernel`` have config-dependent
  FP32 reduction orders or cold-cache autotune races across independent runs.
  In particular:
  - ``fla.modules.conv.triton.kernels.causal_conv1d_bwd_kernel`` computes
    ``b_dw = tl.sum(b_dy * b_x, 0)`` across ``BT=64`` rows with 16 autotuned
    ``(BD, num_warps)`` configs (``BD in [16, 32, 64, 128]``,
    ``num_warps in [4, 8, 16, 32]``) that form 10 distinct FP32 reduction-tree
    equivalence classes on H200, causing cross-process ``conv1d.weight``
    gradient divergence under cold Triton caches.
  - ``fla.ops.utils.cumsum.chunk_local_cumsum_vector_kernel`` (invoked by
    ``chunk_kda_bwd`` as ``chunk_local_cumsum(dg, reverse=True)`` before
    ``kda_gate_bwd``) autotunes ``BS in [32, 64]`` which form 2 distinct FP32
    equivalence classes on H200, causing cross-run divergence in KDA gate
    gradients (``dt_bias``, ``A_log``, ``f_a_proj``, ``f_b_proj``) under
    independent cold Triton caches.
  Pinning the ``causal_conv1d_{fwd,bwd,update}_kernel``, cumsum, and KDA/GLA
  autotuners guarantees bit-identical forward outputs and backward gradients
  across ranks, processes, sequence-length ``NB`` buckets, and cold vs warm
  caches.

Pinning each target ``Autotuner`` to a single canonical ``Config`` object:
  1. Makes ``Autotuner.run`` take the ``len(self.configs) == 1`` fast path,
     completely bypassing both in-process ``self.cache`` and cross-process disk
     cache (``TRITON_CACHE_DIR`` / ``.autotune.json``) lookups/races.
  2. Guarantees decode (``NB=1``), prefill (``NB=2``), and training (``NB>=3``)
     always execute the exact same reduction topology without warm-cache reliance.
  3. Cleanly restores original ``configs`` and ``cache`` via the returned
     ``restore`` callback (and rolls back atomically on partial failure).
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import sys
from typing import Any, Callable


@dataclass(frozen=True)
class _PinSpec:
    module_name: str
    attr_name: str
    preferred_kwargs: tuple[tuple[str, Any], ...]
    preferred_num_warps: int
    max_threads_per_row: int | None = None
    optional: bool = False


# Canonical H200 winners belonging to the bit-exact <= 16 threads/row equivalence class.
PIN_SPECS: tuple[_PinSpec, ...] = (
    _PinSpec(
        "fla.modules.l2norm",
        "l2norm_fwd_kernel",
        (("BT", 8),),
        preferred_num_warps=2,
        max_threads_per_row=16,
    ),
    _PinSpec(
        "fla.modules.l2norm",
        "l2norm_bwd_kernel",
        (("BT", 8),),
        preferred_num_warps=2,
        max_threads_per_row=16,
    ),
    _PinSpec(
        "fla.modules.fused_norm_gate",
        "layer_norm_gated_fwd_kernel",
        (("BT", 32),),
        preferred_num_warps=8,
        max_threads_per_row=16,
    ),
    _PinSpec(
        "fla.modules.fused_norm_gate",
        "layer_norm_gated_bwd_kernel",
        (("BT", 64),),
        preferred_num_warps=16,
        max_threads_per_row=16,
    ),
    _PinSpec(
        "fla.ops.kda.gate",
        "kda_gate_fwd_kernel",
        (("BT", 64),),
        preferred_num_warps=8,
    ),
    _PinSpec(
        "fla.ops.kda.gate",
        "kda_gate_chunk_cumsum_vector_kernel",
        (("BS", 32),),
        preferred_num_warps=2,
    ),
    _PinSpec(
        "fla.ops.kda.gate",
        "kda_gate_bwd_kernel",
        (),
        preferred_num_warps=4,
    ),
    # chunk_kda_bwd calls chunk_local_cumsum(dg, reverse=True); BS=32 vs BS=64 form 2 FP32 classes on H200.
    _PinSpec(
        "fla.ops.utils.cumsum",
        "chunk_local_cumsum_vector_kernel",
        (("BS", 32),),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.kda.wy_fast",
        "recompute_w_u_fwd_kda_kernel",
        (),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.kda.wy_fast",
        "prepare_wy_repr_bwd_kda_kernel",
        (),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        (("BV", 64),),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.common.chunk_delta_h",
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
        (("BV", 64),),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.gla.chunk",
        "chunk_gla_fwd_kernel_o",
        (("BK", 64), ("BV", 64)),
        preferred_num_warps=8,
    ),
    _PinSpec(
        "fla.ops.kda.chunk_bwd",
        "chunk_kda_bwd_kernel_dAv",
        (),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.kda.chunk_bwd",
        "chunk_kda_bwd_kernel_wy_dqkg_fused",
        (("BK", 64), ("BV", 64)),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.kda.chunk_intra",
        "chunk_kda_bwd_kernel_intra",
        (),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.ops.kda.chunk_intra_token_parallel",
        "chunk_kda_fwd_kernel_intra_token_parallel",
        (("BH", 2),),
        preferred_num_warps=1,
    ),
    # Dynamically generated by slime_kl0.megatron.kernels.causal_kda when causal_kda=True.
    _PinSpec(
        "causal_head128",
        "chunk_kda_fwd_kernel_intra_token_parallel",
        (("BH", 2),),
        preferred_num_warps=1,
        optional=True,
    ),
    _PinSpec(
        "fla.ops.kda.chunk_intra",
        "chunk_kda_fwd_kernel_inter_solve_fused",
        (("BK", 32),),
        preferred_num_warps=1,
    ),
    # FLA causal_conv1d Triton kernels (bwd has 10 distinct dw reduction classes across (BD, num_warps)).
    _PinSpec(
        "fla.modules.conv.triton.kernels",
        "causal_conv1d_fwd_kernel",
        (("BD", 64),),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.modules.conv.triton.kernels",
        "causal_conv1d_bwd_kernel",
        (("BD", 64),),
        preferred_num_warps=4,
    ),
    _PinSpec(
        "fla.modules.conv.triton.kernels",
        "causal_conv1d_update_kernel",
        (("BD", 64),),
        preferred_num_warps=4,
    ),
)


def unwrap_autotuner(obj: Any) -> Any:
    """Unwrap Triton ``Heuristics`` / decorator layers to reach the ``Autotuner``."""
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "configs") and hasattr(cur, "cache"):
            return cur
        cur = getattr(cur, "fn", None)
    return None


def select_pinned_config(configs: list[Any], spec: _PinSpec) -> Any:
    """Pick the canonical bit-exact config from ``configs`` (with safe fallback)."""
    if not configs:
        raise RuntimeError(f"Empty autotune config list for {spec.module_name}.{spec.attr_name}")
    pref_kw = dict(spec.preferred_kwargs)
    for cfg in configs:
        cfg_kw = getattr(cfg, "kwargs", {}) or {}
        if cfg_kw == pref_kw and getattr(cfg, "num_warps", None) == spec.preferred_num_warps:
            return cfg

    if spec.max_threads_per_row is not None:
        for cfg in configs:
            cfg_kw = getattr(cfg, "kwargs", {}) or {}
            bt = cfg_kw.get("BT")
            nw = getattr(cfg, "num_warps", None)
            if isinstance(bt, int) and bt > 0 and isinstance(nw, int) and nw > 0:
                if nw * 32 <= bt * spec.max_threads_per_row:
                    return cfg
        raise RuntimeError(
            f"No safe config (num_warps * 32 <= BT * {spec.max_threads_per_row}) found for "
            f"{spec.module_name}.{spec.attr_name}"
        )

    return configs[0]


def _restore_saved(saved: list[tuple[Any, list[Any], dict[Any, Any]]]) -> None:
    for at, orig_configs, orig_cache in reversed(saved):
        at.configs = orig_configs
        at.cache.clear()
        at.cache.update(orig_cache)


def install(
    specs: tuple[_PinSpec, ...] = PIN_SPECS,
) -> tuple[dict[str, str], Callable[[], None]]:
    """Pin FLA Triton autotuners to deterministic reduction-invariant configs.

    Returns ``(pinned_summary, restore_fn)``. If any non-optional kernel fails to
    pin, all previously modified autotuners are rolled back before re-raising.
    """
    saved: list[tuple[Any, list[Any], dict[Any, Any]]] = []
    seen_ids: set[int] = set()
    pinned: dict[str, str] = {}

    try:
        for spec in specs:
            if spec.optional:
                mod = sys.modules.get(spec.module_name)
                if mod is None:
                    continue
            else:
                mod = importlib.import_module(spec.module_name)

            target = getattr(mod, spec.attr_name, None)
            if target is None:
                if spec.optional:
                    continue
                raise AttributeError(f"{spec.module_name} has no attribute {spec.attr_name!r}")

            at = unwrap_autotuner(target)
            if at is None:
                if spec.optional:
                    continue
                raise TypeError(f"{spec.module_name}.{spec.attr_name} is not a Triton Autotuner wrapper")

            if id(at) in seen_ids:
                continue
            seen_ids.add(id(at))

            orig_configs = list(at.configs)
            orig_cache = dict(at.cache)
            chosen = select_pinned_config(orig_configs, spec)
            saved.append((at, orig_configs, orig_cache))
            at.configs = [chosen]
            at.cache.clear()
            pinned[f"{spec.module_name}.{spec.attr_name}"] = str(chosen)
    except Exception:
        _restore_saved(saved)
        raise

    def restore() -> None:
        _restore_saved(saved)

    return pinned, restore


__all__ = ["PIN_SPECS", "install", "select_pinned_config", "unwrap_autotuner"]
