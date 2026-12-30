# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Transactional KL0 patch installer and deterministic DSA backward installer."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Optional

from slime_kl0.megatron.config import KL0Config
from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.integrations.megatron import get_te_grouped_mlp_cls
from slime_kl0.megatron.patch_registry import InstallReport, PatchRegistry


def _clear_graph_decoder_cache_if_loaded(model) -> None:
    gd_mod = sys.modules.get("slime_kl0.megatron.rollout.graph_decode")
    if gd_mod is None:
        return
    clear_fn = getattr(gd_mod, "clear_graph_decoder_cache", None)
    if callable(clear_fn):
        clear_fn(model)


def install_dsa_backward(
    cfg: KL0Config,
    *,
    registry: Optional[PatchRegistry] = None,
) -> Optional[Callable[[], None]]:
    """Install deterministic DSA backward kernel on ``sparse_mla.sparse_mla_bwd``.

    Preserves any already-attached ``attach_dsa_bwd_observer`` wrapper.
    Returns a restore callable (or ``None`` when ``cfg.dsa_backward == 'atomic'``).
    """
    if cfg.dsa_backward == "atomic":
        return None

    if cfg.dsa_backward == "persistent":
        from slime_kl0.megatron.kernels.persistent_dsa import persistent

        def _persistent_bwd(*args, **kwargs):
            kwargs.setdefault("ctas", cfg.persistent_ctas)
            kwargs.setdefault("threads", cfg.persistent_threads)
            kwargs.setdefault("workspace_mib", cfg.persistent_workspace_mib)
            kwargs.setdefault("check_indices", cfg.check_dsa_indices)
            return persistent(*args, **kwargs)

        new_kernel = _persistent_bwd
    elif cfg.dsa_backward == "blocked":
        from slime_kl0.megatron.kernels.blocked_dsa import blocked

        new_kernel = blocked
    else:
        raise ValueError(f"Unsupported dsa_backward: {cfg.dsa_backward!r}")

    _, restore_fn = glm5.rebind_sparse_mla_bwd(new_kernel)
    if registry is not None:
        registry.record_callback("sparse_mla.sparse_mla_bwd", restore_fn)
    return restore_fn


def install_kl0(
    model,
    config: Optional[KL0Config] = None,
    *,
    kda_cache_dir: Optional[Path] = None,
    pin_config_dir: Optional[Path] = None,
) -> InstallReport:
    """Install all enabled kernel patches, alignment guards, and training optimizations.

    Returns an ``InstallReport`` (a ``dict`` subclass) with ``report.uninstall()`` to restore
    every patched site cleanly. Any mid-installation exception automatically rolls back
    already-applied patches before re-raising. Does not modify upstream source files on disk.
    """
    import torch

    cfg = (config or KL0Config.from_env()).validate()
    installed: dict = {}
    registry = PatchRegistry()

    try:
        if cfg.disable_bf16_reduced_precision:
            prev_bf16_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            registry.record_attr(
                torch.backends.cuda.matmul,
                "allow_bf16_reduced_precision_reduction",
                prev_bf16_red,
                label="torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction",
            )
            installed["bf16_reduced_precision_reduction"] = False

        if cfg.triton_pin_mode:
            from triton.runtime.autotuner import Autotuner

            from slime_kl0.megatron.determinism.triton_pin import install as install_pin

            orig_check_disk_cache = install_pin(cfg.triton_pin_mode, config_dir=pin_config_dir)
            registry.record_attr(
                Autotuner,
                "check_disk_cache",
                orig_check_disk_cache,
                label="triton.Autotuner.check_disk_cache",
            )
            installed["triton_pin"] = cfg.triton_pin_mode

        # 1. Deterministic & accelerated kernels
        if cfg.dsa_backward != "atomic":
            install_dsa_backward(cfg, registry=registry)
            installed["dsa_backward"] = cfg.dsa_backward

        if cfg.causal_kda:
            from slime_kl0.megatron.kernels import causal_kda

            target_dir = Path(kda_cache_dir) if kda_cache_dir is not None else Path.cwd() / ".kda_cache"
            target_dir.mkdir(parents=True, exist_ok=True)
            causal_kda.install(target_dir)
            registry.record_callback("causal_kda", causal_kda.uninstall)
            installed["causal_kda"] = str(target_dir)

        if cfg.pin_fla_autotune:
            from slime_kl0.megatron.determinism import fla_autotune

            pinned_fla, restore_fla = fla_autotune.install()
            registry.record_callback("fla_autotune", restore_fla)
            installed["fla_autotune"] = pinned_fla

        if cfg.stable_dsa_index:
            if cfg.fast_dsa:
                from slime_kl0.megatron.kernels.fast_dsa import install as install_fast_dsa

                originals = install_fast_dsa()
                installed["stable_dsa_index"] = "triton_fast_dsa"
            else:
                from slime_kl0.megatron.kernels.sparse_order import install as install_sparse_order

                originals = install_sparse_order()
                installed["stable_dsa_index"] = "sparse_order"
            for target_mod, attr, orig_val in originals:
                registry.record_attr(target_mod, attr, orig_val)

        # 2. Numerical alignment policies
        if cfg.tiled_indexer:
            from slime_kl0.megatron.determinism.indexer_tiles import install as install_indexer_tiles

            undo_indexer = install_indexer_tiles(tile=cfg.cache_tile)
            if callable(undo_indexer):
                registry.record_callback("indexer_tiles", undo_indexer)
            installed["tiled_indexer"] = True

        if cfg.tiled_linear:
            from slime_kl0.megatron.determinism.tiled import install as install_tiled, restore_forward

            tiled_origs = list(install_tiled(model, "attn", tile=cfg.cache_tile))
            if cfg.sparse_output_layer:
                tiled_origs.extend(install_tiled(model, "mlp", tile=cfg.cache_tile))
            else:
                tiled_origs.extend(install_tiled(model, "rest", tile=cfg.cache_tile))
            for mod, orig_fwd in tiled_origs:
                registry.record_callback(
                    f"tiled:{type(mod).__name__}.forward",
                    lambda m=mod, orig=orig_fwd, _restore=restore_forward: _restore(m, orig),
                )
            installed["tiled_linear"] = True

        if cfg.sparse_output_layer:
            from slime_kl0.megatron.training import sparse_output

            sparse_output.install(model, tile=cfg.cache_tile)
            registry.record_callback("sparse_output", lambda m=model: sparse_output.uninstall(m))
            installed["sparse_output_layer"] = True

        if cfg.tiled_mhc:
            glm5_layer = glm5.get_glm5_layer_module()

            if cfg.fast_mhc:
                from slime_kl0.megatron.kernels.fast_mhc import install as install_fast_mhc

                orig_pre, orig_post = install_fast_mhc()
                registry.record_attr(glm5_layer, "mhc_pre", orig_pre, label="glm5_next.mhc_pre")
                registry.record_attr(glm5_layer, "mhc_post", orig_post, label="glm5_next.mhc_post")
                installed["tiled_mhc"] = "triton_fast_mhc"
            else:
                from slime_kl0.megatron.determinism.mhc_tiles import install as install_mhc

                orig_pre = install_mhc()
                registry.record_attr(glm5_layer, "mhc_pre", orig_pre, label="glm5_next.mhc_pre")
                installed["tiled_mhc"] = "mhc_tiles"

        if cfg.tiled_router:
            from slime_kl0.megatron.determinism.router_tiles import install as install_router

            router_origs = install_router(model, tile=cfg.cache_tile)
            for router_mod, orig_gating in router_origs:
                registry.record_attr(router_mod, "gating", orig_gating, label="router.gating")
            installed["tiled_router"] = True

        if cfg.moe_capacity_rows > 0:
            TEGroupedMLP = get_te_grouped_mlp_cls()

            if cfg.fast_moe_pad:
                from slime_kl0.megatron.determinism.fast_moe_pad import install_fast as install_moe
            else:
                from slime_kl0.megatron.determinism.fixed_moe import install as install_moe

            orig_moe_fwd = install_moe(
                model,
                cfg.moe_capacity_rows,
                train_mode=cfg.train_moe_pad,
                eval_mode=cfg.rollout_moe_pad,
            )
            if orig_moe_fwd is not None:
                registry.record_attr(TEGroupedMLP, "forward", orig_moe_fwd, label="TEGroupedMLP.forward")
            installed["moe_pad"] = dict(
                train=cfg.train_moe_pad,
                rollout=cfg.rollout_moe_pad,
                capacity=cfg.moe_capacity_rows,
                fast_eval=cfg.fast_moe_pad,
            )

        # 3. Training-side KL0 optimizations
        if cfg.response_only_logprob:
            from slime_kl0.megatron.training import resp_logprob

            resp_logprob.install(use_triton=cfg.triton_det_logprob)
            registry.record_callback("resp_logprob", resp_logprob.uninstall)
            installed["response_only_logprob"] = True
            installed["triton_det_logprob"] = cfg.triton_det_logprob

        registry.record_callback(
            "graph_decode.cache",
            lambda m=model: _clear_graph_decoder_cache_if_loaded(m),
        )
    except Exception:
        registry.uninstall()
        raise

    installed["rollout_backend"] = cfg.rollout_backend
    installed["piecewise_graph_decode"] = cfg.piecewise_graph_decode
    installed["moe_mask_dummy"] = cfg.moe_mask_dummy
    return InstallReport(installed, registry=registry)


__all__ = ["InstallReport", "PatchRegistry", "install_dsa_backward", "install_kl0"]
