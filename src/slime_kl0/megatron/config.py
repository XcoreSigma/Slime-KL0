"""Central configuration for single-framework Megatron KL0 training and rollout."""
from __future__ import annotations

from dataclasses import dataclass
import os


def parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable consistently across all entrypoints.

    Treats "", "0", "false", "no", "off" (case-insensitive, whitespace-trimmed) as False,
    any other non-empty value as True, and unset variables as `default`.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


VALID_ROLLOUT_BACKENDS = ("seq", "batched_eager", "piecewise_graph", "native_train")


def normalize_rollout_backend(raw: str) -> str:
    """Normalize a rollout backend name."""
    return raw.strip().lower()


@dataclass(frozen=True)
class KL0Config:
    """Runtime toggles for strict train-inference KL0 and deterministic training."""

    # Deterministic DSA backward backend: "persistent" (recommended), "blocked", or "atomic".
    dsa_backward: str = "persistent"
    persistent_ctas: int = 132
    persistent_threads: int = 512
    persistent_workspace_mib: int = 1200
    check_dsa_indices: bool = True

    # KDA operator fix: disable FLA safe_gate prefix dependence with head_dim=128 specialization.
    causal_kda: bool = True

    # Stable DSA indexer scoring (128x128 FP32 tiles + stable argsort).
    stable_dsa_index: bool = True

    # Fixed 128-row projection tiling for length invariance.
    tiled_linear: bool = True
    tiled_mhc: bool = True
    tiled_router: bool = True
    tiled_indexer: bool = True
    disable_bf16_reduced_precision: bool = True

    # MoE deterministic row bucketing.
    # Recommended: train_pad="floor" (non-empty >=256, 128-multiple), rollout_pad="active" (non-empty >=128).
    train_moe_pad: str = "floor"
    rollout_moe_pad: str = "active"
    moe_capacity_rows: int = 2048

    # Training-side KL0 accelerators (response-only logprob, sparse output layer, Triton det_logprob).
    response_only_logprob: bool = True
    sparse_output_layer: bool = True
    triton_det_logprob: bool = True

    # Rollout decode accelerators (Triton mHC / Triton DSA / Fast MoE Eval / Piecewise CUDA Graph).
    fast_mhc: bool = True
    fast_dsa: bool = True
    fast_moe_pad: bool = True
    piecewise_graph_decode: bool = True
    moe_mask_dummy: bool = True

    # Dual-cache Megatron incremental rollout.
    cache_tile: int = 128
    compact_decode: bool = True
    reuse_kda_bounds: bool = True
    rollout_backend: str = "piecewise_graph"

    # Optional runtime GPU memory cap fraction (None -> runtime default).
    mem_fraction: float | None = None

    # Optional cross-node Triton autotune pinning.
    triton_pin_mode: str = ""

    # Pin FLA Triton autotune configs to reduction-invariant choices across NB buckets & caches.
    # Appended after legacy fields to preserve positional-argument compatibility.
    pin_fla_autotune: bool = True

    def validate(self) -> "KL0Config":
        if self.dsa_backward not in ("persistent", "blocked", "atomic"):
            raise ValueError(f"Unsupported dsa_backward: {self.dsa_backward}")
        if self.train_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported train_moe_pad: {self.train_moe_pad}")
        if self.rollout_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported rollout_moe_pad: {self.rollout_moe_pad}")
        if self.rollout_backend not in VALID_ROLLOUT_BACKENDS:
            raise ValueError(f"Unsupported rollout_backend: {self.rollout_backend}")
        if self.cache_tile <= 0:
            raise ValueError(f"cache_tile must be positive, got {self.cache_tile}")
        if self.moe_capacity_rows <= 0:
            raise ValueError(f"moe_capacity_rows must be positive, got {self.moe_capacity_rows}")
        if self.mem_fraction is not None and not (0.0 < self.mem_fraction <= 1.0):
            raise ValueError(f"mem_fraction must be in (0, 1], got {self.mem_fraction}")
        return self

    @classmethod
    def preset(cls, name: str) -> "KL0Config":
        """Build a named configuration preset.

        - ``"default"``: Fastest strict KL0 configuration (Triton mHC/DSA/logprob,
          fast MoE eval padding, piecewise CUDA-graph batched decode).
        - ``"compat"``: Designed to match the historical ``train-rows/floor`` operator
          stack (PyTorch mHC tiles, ``sparse_order``, ``fixed_moe``, chunked logprob,
          sequential dual-cache rollout). Verified on same-run sampler/trainer KL0;
          step-by-step grad/param/Adam cross-auditing of the current commit against
          historical ``train-rows/floor`` has not been re-run.
        """
        key = name.strip().lower()
        if key == "default":
            return cls().validate()
        if key == "compat":
            return cls(
                triton_det_logprob=False,
                fast_mhc=False,
                fast_dsa=False,
                fast_moe_pad=False,
                piecewise_graph_decode=False,
                moe_mask_dummy=False,
                rollout_backend="seq",
            ).validate()
        raise ValueError(f"Unsupported KL0 preset: {name!r} (expected 'default' or 'compat')")

    @classmethod
    def from_env(cls) -> "KL0Config":
        base = cls.preset(os.getenv("KL0_PRESET", "default"))
        fast_mhc = parse_bool_env("FAST_MHC", base.fast_mhc)
        fast_dsa = parse_bool_env("FAST_DSA", base.fast_dsa)
        piecewise_graph = parse_bool_env("PIECEWISE_GRAPH", base.piecewise_graph_decode)
        raw_backend = os.getenv("ROLLOUT_BACKEND", "").strip()
        default_backend = base.rollout_backend
        if not raw_backend and not piecewise_graph and default_backend == "piecewise_graph":
            default_backend = "batched_eager"
        rollout_backend = normalize_rollout_backend(raw_backend) if raw_backend else default_backend
        raw_mem = os.getenv("MEM_FRACTION", "").strip()
        mem_fraction = float(raw_mem) if raw_mem else base.mem_fraction
        return cls(
            dsa_backward=os.getenv("DSA_BACKEND", base.dsa_backward),
            persistent_ctas=int(os.getenv("PERSISTENT_CTAS", str(base.persistent_ctas))),
            persistent_threads=int(os.getenv("PERSISTENT_THREADS", str(base.persistent_threads))),
            persistent_workspace_mib=int(os.getenv("PERSISTENT_WORKSPACE_MIB", str(base.persistent_workspace_mib))),
            check_dsa_indices=parse_bool_env("CHECK_DSA_INDICES", base.check_dsa_indices),
            causal_kda=parse_bool_env("CAUSAL_DIAG", base.causal_kda),
            pin_fla_autotune=parse_bool_env("PIN_FLA_AUTOTUNE", base.pin_fla_autotune),
            stable_dsa_index=parse_bool_env("STABLE_IX", base.stable_dsa_index),
            tiled_linear=parse_bool_env("TILED", base.tiled_linear),
            tiled_mhc=parse_bool_env("MHC_TILES", base.tiled_mhc),
            tiled_router=parse_bool_env("ROUTER_TILES", base.tiled_router),
            tiled_indexer=parse_bool_env("INDEXER_TILES", base.tiled_indexer),
            disable_bf16_reduced_precision=parse_bool_env("NO_BF16_RED", base.disable_bf16_reduced_precision),
            train_moe_pad=os.getenv("TRAIN_PAD", base.train_moe_pad),
            rollout_moe_pad=os.getenv("MOE_PAD", base.rollout_moe_pad),
            moe_capacity_rows=int(os.getenv("EXPERT_ROWS", str(base.moe_capacity_rows))),
            response_only_logprob=parse_bool_env("RESP_ONLY_LP", base.response_only_logprob),
            sparse_output_layer=parse_bool_env("SPARSE_OUTPUT", base.sparse_output_layer),
            triton_det_logprob=parse_bool_env("DET_TRITON_LP", base.triton_det_logprob),
            fast_mhc=fast_mhc,
            fast_dsa=fast_dsa,
            fast_moe_pad=parse_bool_env("FAST_MOE_PAD", base.fast_moe_pad),
            piecewise_graph_decode=piecewise_graph,
            moe_mask_dummy=parse_bool_env("MOE_MASK_DUMMY", base.moe_mask_dummy),
            cache_tile=int(os.getenv("TILE", str(base.cache_tile))),
            compact_decode=parse_bool_env("FAST", base.compact_decode),
            reuse_kda_bounds=parse_bool_env("REUSE_BOUNDS", base.reuse_kda_bounds),
            rollout_backend=rollout_backend,
            mem_fraction=mem_fraction,
            triton_pin_mode=os.getenv("PIN", base.triton_pin_mode),
        ).validate()
