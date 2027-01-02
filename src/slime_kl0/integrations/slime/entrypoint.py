"""Top-level upstream slime/Ray entrypoints and cross-process actor-handle binding.

Upstream ``slime`` (``d07f0eb1``) runs the driver (``slime/train.py``) and ``RolloutManager``
(``slime/ray/rollout.py``) in separate Ray processes and loads ``--rollout-function-path`` /
``--rollout-data-postprocess-path`` via ``load_function()`` (module-level callables only).

This module provides:
1. ``validate_shared_ray_args(args)``: fail-closed validation of the supported synchronous
   shared-Megatron mode (explicitly rejecting unsupported offload/release/eval/async modes
   and requiring ``get_mismatch_metrics=True`` + ``kl0_trace_dir`` for pre-update audits).
2. ``create_shared_training_models(...)`` + ``bind_shared_actors(...)`` / ``resolve_shared_actors(...)``
   / ``unbind_shared_actors(...)``: reuses upstream ``create_training_models(..., actor_cls=...)``,
   extracts the real ``RayTrainGroup`` actor handles, and publishes them through a named Ray
   registry actor so ``RolloutManager`` resolves real handles across processes.
3. Top-level ``generate_shared_rollout(args, rollout_id, data_source, evaluation=False)`` and
   ``shared_rollout_postprocess(args, rollout_id, rollout_data)`` directly usable as
   ``--rollout-function-path`` and ``--rollout-data-postprocess-path``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

from ...backends import Backend, EngineMode
from ...backends.megatron.engine import (
    VALID_MOE_DISPATCHERS,
    VALID_MOE_EXPERT_GEMMS,
    resolve_effective_moe_backends,
)
from ...config import AuditPolicy
from .options import backend_policy
from .shared_actor import (
    audit_shared_rollout_data,
    create_shared_megatron_actor_cls,
    make_shared_rollout_fn,
)

SHARED_ROLLOUT_FUNCTION_PATH = "slime_kl0.integrations.slime.entrypoint.generate_shared_rollout"
SHARED_POSTPROCESS_HOOK_PATH = "slime_kl0.integrations.slime.entrypoint.shared_rollout_postprocess"
DEFAULT_ACTOR_REGISTRY_NAMESPACE = "slime_kl0"
_SGLANG_SAMPLE_HOOK = "slime_kl0.integrations.slime.dual_engine.capture_sample"
_SGLANG_REPLAY_HOOK = "slime_kl0.integrations.slime.dual_engine.audit_batch"

# Explicit in-process registry used ONLY when ``use_ray=False`` (CPU tests / single-process doubles).
_LOCAL_ACTOR_REGISTRIES: dict[tuple[str, str], tuple[Any, ...]] = {}
# Strong references to Ray named registry actor handles kept alive until ``unbind_shared_actors()``.
_RAY_REGISTRY_HANDLES: dict[tuple[str, str], Any] = {}
# Per-process cache of resolved Ray actor handle tuples keyed by ``(namespace, registry_name)``.
_RESOLVED_RAY_ACTORS: dict[tuple[str, str], tuple[Any, ...]] = {}
# Per-process cache for tokenizers resolved from serializable ``args.kl0_tokenizer_path``.
_TOKENIZER_CACHE: dict[tuple[str, bool], Any] = {}


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    return importlib.util.find_spec(name) is not None


def _resolve_tokenizer(args: Any) -> Any:
    tokenizer = getattr(args, "kl0_tokenizer", None)
    tokenizer_path = getattr(args, "kl0_tokenizer_path", None)
    if tokenizer is not None and tokenizer_path is not None:
        raise ValueError("set either args.kl0_tokenizer_path or args.kl0_tokenizer, not both")
    if tokenizer is not None:
        return tokenizer
    if tokenizer_path is None:
        return None
    if not isinstance(tokenizer_path, str) or not tokenizer_path.strip():
        raise ValueError("args.kl0_tokenizer_path must be a non-empty string")
    trust_remote_code = bool(getattr(args, "trust_remote_code", True))
    cache_key = (tokenizer_path, trust_remote_code)
    if cache_key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[cache_key]

    if "slime.utils.processing_utils" in sys.modules or _module_available("slime"):
        from slime.utils.processing_utils import load_tokenizer

        loaded = load_tokenizer(tokenizer_path, trust_remote_code=trust_remote_code)
    elif _module_available("transformers"):
        from transformers import AutoTokenizer

        loaded = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=trust_remote_code)
    else:
        raise ImportError(
            "loading args.kl0_tokenizer_path requires slime.utils.processing_utils.load_tokenizer "
            "or transformers.AutoTokenizer"
        )
    _TOKENIZER_CACHE[cache_key] = loaded
    return loaded


def _resolve_eos_token_ids(args: Any) -> tuple[int, ...]:
    raw = getattr(args, "kl0_eos_token_ids", None)
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        ids: list[int] = []
        for part in parts:
            if not part.isascii() or not part.isdigit():
                raise ValueError(f"invalid token ID in args.kl0_eos_token_ids: {part!r}")
            ids.append(int(part))
        return tuple(ids)
    if type(raw) is int:
        if raw < 0:
            raise ValueError("args.kl0_eos_token_ids entries must be non-negative integers")
        return (raw,)
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        ids = []
        for item in raw:
            if type(item) is not int or item < 0:
                raise ValueError(f"args.kl0_eos_token_ids entries must be non-negative integers, got {item!r}")
            ids.append(item)
        return tuple(ids)
    raise TypeError(f"unsupported args.kl0_eos_token_ids type: {type(raw).__name__}")


def _resolve_reward_fn(args: Any) -> Callable[[Any, Any], float] | None:
    reward_fn = getattr(args, "kl0_reward_fn", None)
    reward_fn_path = getattr(args, "kl0_reward_fn_path", None)
    if reward_fn is not None and reward_fn_path is not None:
        raise ValueError("set either args.kl0_reward_fn_path or args.kl0_reward_fn, not both")
    if reward_fn is not None:
        if not callable(reward_fn):
            raise TypeError("args.kl0_reward_fn must be callable")
        return reward_fn
    if reward_fn_path is None:
        return None
    if not isinstance(reward_fn_path, str) or not reward_fn_path.strip():
        raise ValueError("args.kl0_reward_fn_path must be a non-empty string")

    if "slime.utils.misc" in sys.modules or _module_available("slime"):
        from slime.utils.misc import load_function

        loaded = load_function(reward_fn_path)
    else:
        if "." not in reward_fn_path:
            raise ValueError(f"invalid callable path for args.kl0_reward_fn_path: {reward_fn_path!r}")
        module_name, attr_name = reward_fn_path.rsplit(".", 1)
        loaded = getattr(importlib.import_module(module_name), attr_name)
    if not callable(loaded):
        raise TypeError(f"args.kl0_reward_fn_path {reward_fn_path!r} did not resolve to a callable")
    return loaded


def megatron_dispatcher_cli_args(
    moe_dispatcher: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return pre-model-construction Megatron CLI flags for homogeneous rollout/training."""
    if moe_dispatcher is None:
        resolved, _, _, _ = resolve_effective_moe_backends(env)
    else:
        resolved = str(moe_dispatcher).strip().lower()
        if resolved not in VALID_MOE_DISPATCHERS:
            raise ValueError(
                f"Unsupported moe_dispatcher: {moe_dispatcher!r} (expected one of {VALID_MOE_DISPATCHERS})"
            )
    if resolved == "alltoall":
        return ("--moe-token-dispatcher-type", "alltoall")
    return (
        "--moe-token-dispatcher-type",
        "flex",
        "--moe-enable-deepep",
        "--moe-flex-dispatcher-backend",
        "deepep",
    )


# Importing the audit hooks must leave SGLang-only jobs' environment untouched.
_DRIVER_DG_CACHE = os.environ.get("DG_JIT_CACHE_DIR", "").strip()


def _sync_sglang_dg_cache_env() -> None:
    """Restore a driver path overwritten during slime imports, only for shared jobs."""
    dg_dir = os.environ.get("DG_JIT_CACHE_DIR", "").strip()
    wrapper = sys.modules.get("sglang.srt.layers.deep_gemm_wrapper.compile_utils")
    setting = getattr(getattr(wrapper, "envs", None), "SGLANG_DG_CACHE_DIR", None)
    if _DRIVER_DG_CACHE and setting is not None and dg_dir == setting.get():
        dg_dir = _DRIVER_DG_CACHE
        os.environ["DG_JIT_CACHE_DIR"] = dg_dir
    if dg_dir:
        os.environ["SGLANG_DG_CACHE_DIR"] = dg_dir


def megatron_actor_runtime_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build explicit MoE backend, JIT cache, and evidence env vars for Ray training actors."""
    src = os.environ if env is None else env
    disp, gemm, _, _ = resolve_effective_moe_backends(src)
    out = {
        "MOE_DISPATCHER": disp,
        "MOE_EXPERT_GEMM": gemm,
    }
    for key in (
        "KL0_PRESET",
        "MEGATRON_KL0_CACHE_MODE",
        "MEGATRON_KL0_CACHE_ROOT",
        "TRITON_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "TILELANG_KERNEL_CACHE_USE_LIB_STAMP",
        "CUDA_CACHE_PATH",
        "TORCH_EXTENSIONS_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "FLASHINFER_WORKSPACE_BASE",
        "MEGATRON_KL0_KDA_CACHE_DIR",
        "MEGATRON_KL0_LEADER_PRECOMPILE",
        "DG_JIT_CACHE_DIR",
        "SGLANG_DG_CACHE_DIR",
        "MEGATRON_KL0_DEEPGEMM_CACHE_MODE",
        "MEGATRON_KL0_GRAPH_MOE_STATIC",
        "MEGATRON_KL0_GRAPH_DSA_MLA",
        "MEGATRON_KL0_DEEPGEMM_MASKED_EVAL",
        "MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS",
        "MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP",
        "MEGATRON_KL0_SHARED_PREFIX_PREFILL",
        "MEGATRON_KL0_EOS_SYNC_INTERVAL",
        "MEGATRON_KL0_DIRECT_DEEPEP_STREAM",
        "MEGATRON_KL0_DIRECT_DEEPEP_GRAPH",
        "MEGATRON_KL0_MOE_EVIDENCE_DIR",
    ):
        val = str(src.get(key, "") or "").strip()
        if val:
            out[key] = val
    if "DG_JIT_CACHE_DIR" in out:
        out["SGLANG_DG_CACHE_DIR"] = out["DG_JIT_CACHE_DIR"]
    return out


def _resolve_shared_moe_config(
    args: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    # RolloutManager may run outside the training actors' runtime_env.
    # Once configured by the driver, validate its serialized choice there.
    bound_disp = getattr(args, "kl0_moe_dispatcher", None)
    bound_gemm = getattr(args, "kl0_moe_expert_gemm", None)
    if bound_disp is not None or bound_gemm is not None:
        if bound_disp not in VALID_MOE_DISPATCHERS or bound_gemm not in VALID_MOE_EXPERT_GEMMS:
            raise ValueError(f"Invalid driver MoE backends: {(bound_disp, bound_gemm)!r}")
        return bound_disp, bound_gemm
    cfg = getattr(args, "kl0_config", None)
    if cfg is not None:
        disp = str(getattr(cfg, "moe_dispatcher", "") or "").strip().lower()
        gemm = str(getattr(cfg, "moe_expert_gemm", "") or "").strip().lower()
        if disp or gemm:
            env_disp, env_gemm, _, _ = resolve_effective_moe_backends(env)
            disp = disp or env_disp
            gemm = gemm or env_gemm
            if disp not in VALID_MOE_DISPATCHERS:
                raise ValueError(
                    f"Unsupported kl0_config.moe_dispatcher: {disp!r} (expected one of {VALID_MOE_DISPATCHERS})"
                )
            if gemm not in VALID_MOE_EXPERT_GEMMS:
                raise ValueError(
                    f"Unsupported kl0_config.moe_expert_gemm: {gemm!r} (expected one of {VALID_MOE_EXPERT_GEMMS})"
                )
            return disp, gemm
    disp, gemm, _, _ = resolve_effective_moe_backends(env)
    return disp, gemm


def _validate_megatron_dispatcher_args(args: Any, moe_dispatcher: str) -> None:
    """Validate pre-model-construction Megatron dispatcher CLI args when present on ``args``."""
    has_type = hasattr(args, "moe_token_dispatcher_type")
    has_enable = hasattr(args, "moe_enable_deepep")
    has_backend = hasattr(args, "moe_flex_dispatcher_backend")
    if not (has_type or has_enable or has_backend):
        return

    hint = " ".join(megatron_dispatcher_cli_args(moe_dispatcher))
    args_type = getattr(args, "moe_token_dispatcher_type", None)
    args_enable = getattr(args, "moe_enable_deepep", None)
    args_backend = getattr(args, "moe_flex_dispatcher_backend", None)

    if moe_dispatcher == "deepep":
        if has_type and (args_type is None or str(args_type).strip().lower() != "flex"):
            raise ValueError(
                f"shared Megatron KL0 with MOE_DISPATCHER=deepep requires pre-model-construction "
                f"moe_token_dispatcher_type='flex', got {args_type!r}. Pass `{hint}` before model "
                "construction, or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
            )
        if has_enable and args_enable is False:
            raise ValueError(
                f"shared Megatron KL0 with MOE_DISPATCHER=deepep requires moe_enable_deepep=True, "
                f"got False. Pass `{hint}` before model construction, or switch to "
                "MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
            )
        if has_backend and args_backend is not None and str(args_backend).strip().lower() != "deepep":
            raise ValueError(
                f"shared Megatron KL0 with MOE_DISPATCHER=deepep requires "
                f"moe_flex_dispatcher_backend='deepep', got {args_backend!r}. Pass `{hint}` before "
                "model construction, or switch to MOE_DISPATCHER=alltoall (or KL0_PRESET=compat)."
            )
    else:
        if has_type and args_type is not None and str(args_type).strip().lower() != "alltoall":
            raise ValueError(
                f"shared Megatron KL0 with MOE_DISPATCHER=alltoall conflicts with "
                f"moe_token_dispatcher_type={args_type!r}. Pass `{hint}` before model construction, "
                "or set MOE_DISPATCHER=deepep."
            )
        if has_enable and args_enable is True:
            raise ValueError(
                f"shared Megatron KL0 with MOE_DISPATCHER=alltoall conflicts with "
                f"moe_enable_deepep=True. Pass `{hint}` before model construction, "
                "or set MOE_DISPATCHER=deepep."
            )


def configure_kl0(args: Any) -> Callable:
    """Set up rollout hooks before manager creation and return the training factory."""
    backend = Backend(args.kl0_backend)
    policy = backend_policy(args, backend)
    postprocess = getattr(args, "rollout_data_postprocess_path", None)
    if backend.mode is EngineMode.SINGLE:
        validate_shared_ray_args(args)
        if postprocess == _SGLANG_REPLAY_HOOK or getattr(args, "rollout_sample_hook_path", None):
            raise ValueError("the Megatron rollout cannot run SGLang hooks")
        current = getattr(args, "rollout_function_path", None)
        if current not in (None, "slime.rollout.sglang_rollout.generate_rollout", SHARED_ROLLOUT_FUNCTION_PATH):
            raise ValueError("cannot replace a custom rollout function with the Megatron backend")
        args.rollout_function_path = SHARED_ROLLOUT_FUNCTION_PATH
        moe_dispatcher, moe_expert_gemm = _resolve_shared_moe_config(args)
        args.kl0_moe_dispatcher = moe_dispatcher
        args.kl0_moe_expert_gemm = moe_expert_gemm
        _sync_sglang_dg_cache_env()
        create_models = create_shared_training_models
    else:
        if getattr(args, "rollout_function_path", None) == SHARED_ROLLOUT_FUNCTION_PATH:
            raise ValueError("SGLang requires its own rollout function")
        if not getattr(args, "get_mismatch_metrics", False):
            raise ValueError("SGLang audit requires --get-mismatch-metrics")
        if not str(getattr(args, "kl0_trace_dir", None) or "").strip():
            raise ValueError("SGLang audit requires args.kl0_trace_dir")
        if postprocess not in (None, _SGLANG_REPLAY_HOOK):
            raise ValueError("cannot replace an existing rollout data postprocess hook")

        from slime.ray.placement_group import create_training_models as create_models

        hooks = list(getattr(args, "rollout_sample_hook_path", None) or [])
        args.rollout_sample_hook_path = [_SGLANG_SAMPLE_HOOK] + [h for h in hooks if h != _SGLANG_SAMPLE_HOOK]
        args.rollout_data_postprocess_path = _SGLANG_REPLAY_HOOK

    args.kl0_architecture = backend.architecture.value
    args.kl0_engine_mode = backend.mode.value
    args.kl0_policy = policy.value
    return create_models


def _handles_use_ray(handles: Sequence[Any]) -> bool:
    return bool(handles) and hasattr(getattr(handles[0], "generate_shared_rollout", None), "remote")


def validate_shared_ray_args(
    args: Any,
    *,
    require_trace_dir: bool = True,
    require_rollout_function_path: bool = False,
) -> None:
    """Validate that ``args`` selects the supported synchronous shared-Megatron Ray mode.

    Explicitly fails closed on unsupported offload, release, eval, async, critic, or external
    SGLang combinations instead of silently falling back or skipping pre-update audits.
    """
    backend_policy(args, Backend.MEGATRON)
    if getattr(args, "offload_train", False):
        raise NotImplementedError("shared Megatron KL0 does not support --offload-train")
    if getattr(args, "offload_rollout", False):
        raise NotImplementedError("shared Megatron KL0 does not support --offload-rollout")
    if getattr(args, "release_train", False):
        raise NotImplementedError("shared Megatron KL0 does not support --release-train")
    if getattr(args, "eval_interval", None) is not None:
        raise NotImplementedError("shared Megatron KL0 does not support --eval-interval")
    if getattr(args, "use_critic", False):
        raise NotImplementedError("shared Megatron KL0 does not support --use-critic yet")
    if getattr(args, "use_fault_tolerance", False):
        raise NotImplementedError("shared Megatron KL0 does not support --use-fault-tolerance")
    if getattr(args, "fully_async", False) or getattr(args, "rollout_mode", None) == "async":
        raise NotImplementedError("shared Megatron KL0 only supports synchronous rollout mode")
    if getattr(args, "debug_rollout_only", False) or getattr(args, "debug_train_only", False):
        raise ValueError("shared Megatron KL0 requires joint rollout and training (not debug_*_only)")
    if getattr(args, "rollout_external", False):
        raise ValueError("shared Megatron KL0 cannot be combined with --rollout-external")
    if int(getattr(args, "rollout_num_gpus", 0) or 0) != 0:
        raise ValueError("shared Megatron KL0 requires --rollout-num-gpus 0 (no separate SGLang engines)")

    transport = getattr(args, "rollout_data_transport", "object-store")
    if transport is not None and transport != "object-store":
        raise NotImplementedError(
            f"shared Megatron KL0 only supports rollout_data_transport='object-store', got {transport!r}"
        )

    if int(getattr(args, "tensor_model_parallel_size", 1) or 1) != 1:
        raise ValueError("shared Megatron KL0 requires tensor_model_parallel_size=1")
    if int(getattr(args, "pipeline_model_parallel_size", 1) or 1) != 1:
        raise ValueError("shared Megatron KL0 requires pipeline_model_parallel_size=1")
    if int(getattr(args, "context_parallel_size", 1) or 1) != 1:
        raise ValueError("shared Megatron KL0 requires context_parallel_size=1")
    if getattr(args, "rollout_temperature", 1) != 1:
        raise ValueError("shared Megatron KL0 requires rollout_temperature=1")

    if getattr(args, "rollout_top_p", 1.0) != 1.0 or getattr(args, "rollout_top_k", -1) not in (-1, 0):
        raise ValueError("shared Megatron KL0 requires unfiltered sampling")
    if getattr(args, "update_weight_transport", None) == "disk":
        raise ValueError("shared actors update in place and cannot reload rollout weights from disk")

    moe_dispatcher, _ = _resolve_shared_moe_config(args)
    _validate_megatron_dispatcher_args(args, moe_dispatcher)

    if getattr(args, "kl0_tokenizer", None) is not None and getattr(args, "kl0_tokenizer_path", None) is not None:
        raise ValueError("set either args.kl0_tokenizer_path or args.kl0_tokenizer, not both")
    tok_path = getattr(args, "kl0_tokenizer_path", None)
    if tok_path is not None and (not isinstance(tok_path, str) or not tok_path.strip()):
        raise ValueError("args.kl0_tokenizer_path must be a non-empty string")
    if getattr(args, "kl0_reward_fn", None) is not None and getattr(args, "kl0_reward_fn_path", None) is not None:
        raise ValueError("set either args.kl0_reward_fn_path or args.kl0_reward_fn, not both")
    rf_path = getattr(args, "kl0_reward_fn_path", None)
    if rf_path is not None and (not isinstance(rf_path, str) or not rf_path.strip()):
        raise ValueError("args.kl0_reward_fn_path must be a non-empty string")

    if require_rollout_function_path:
        fn_path = getattr(args, "rollout_function_path", None)
        if fn_path != SHARED_ROLLOUT_FUNCTION_PATH:
            raise ValueError(
                f"expected rollout_function_path={SHARED_ROLLOUT_FUNCTION_PATH!r}, got {fn_path!r}"
            )

    if getattr(args, "kl0_enable_train_audit", True):
        # Upstream MegatronTrainRayActor.train_actor skips independent pre-update compute_log_prob
        # under can_reuse_log_probs_in_loss unless get_mismatch_metrics=True.
        if not getattr(args, "get_mismatch_metrics", False):
            raise ValueError(
                "shared Megatron KL0 pre-update audit requires --get-mismatch-metrics (get_mismatch_metrics=True) "
                "so MegatronTrainRayActor computes independent pre-update log_probs before train()"
            )
        if require_trace_dir:
            trace_dir = getattr(args, "kl0_trace_dir", None)
            if not trace_dir or not str(trace_dir).strip():
                raise ValueError(
                    "shared Megatron KL0 requires a job-specific shared filesystem path in args.kl0_trace_dir "
                    "(BatchBuilder.split_by_dp forwards sample_indices without weight_versions)"
                )


def extract_actor_handles(actor_model: Any) -> tuple[Any, ...]:
    """Extract real Ray actor handles from upstream ``RayTrainGroup`` or an explicit sequence."""
    if isinstance(actor_model, Sequence) and not isinstance(actor_model, (str, bytes)):
        handles = tuple(actor_model)
    else:
        raw = getattr(actor_model, "_actor_handlers", None)
        if raw is None:
            raw = getattr(actor_model, "actor_handlers", None)
        if raw is None:
            raise TypeError(
                f"cannot extract Ray actor handles from {type(actor_model).__name__}: "
                "expected RayTrainGroup._actor_handlers"
            )
        handles = tuple(raw)
    if not handles:
        raise ValueError("actor group contains no actor handles")
    return handles


def _create_ray_registry_actor(registry_name: str, namespace: str, handles: tuple[Any, ...]) -> Any:
    import ray

    @ray.remote(num_cpus=0)
    class _SharedActorRegistry:
        def __init__(self, actors: list[Any]) -> None:
            self._actors = list(actors)

        def get_actors(self) -> list[Any]:
            return list(self._actors)

    return _SharedActorRegistry.options(
        name=registry_name,
        namespace=namespace,
        num_cpus=0,
    ).remote(list(handles))


def bind_shared_actors(
    actor_model_or_handles: Any,
    *,
    registry_name: str,
    namespace: str = DEFAULT_ACTOR_REGISTRY_NAMESPACE,
    use_ray: bool | None = None,
) -> Any:
    """Publish real actor handles for cross-process lookup by ``generate_shared_rollout``.

    - When ``use_ray=True`` (or handles are real Ray actor handles), creates a named Ray actor
      in ``namespace`` holding the handle list so the separate ``RolloutManager`` process can
      resolve them via ``ray.get_actor(registry_name, namespace=namespace)``.
    - When ``use_ray=False`` (local CPU doubles), stores them in the explicit local registry.
    """
    if not isinstance(registry_name, str) or not registry_name.strip():
        raise ValueError("registry_name must be a non-empty string")
    handles = extract_actor_handles(actor_model_or_handles)
    ray_mode = _handles_use_ray(handles) if use_ray is None else bool(use_ray)
    key = (namespace, registry_name)
    if ray_mode:
        registry_actor = _create_ray_registry_actor(registry_name, namespace, handles)
        _RAY_REGISTRY_HANDLES[key] = registry_actor
        _RESOLVED_RAY_ACTORS.pop(key, None)
        return registry_actor
    _LOCAL_ACTOR_REGISTRIES[key] = handles
    _RESOLVED_RAY_ACTORS.pop(key, None)
    return handles


def resolve_shared_actors(
    registry_name: str,
    *,
    namespace: str = DEFAULT_ACTOR_REGISTRY_NAMESPACE,
    use_ray: bool | None = None,
) -> tuple[Any, ...]:
    """Resolve previously bound shared actor handles inside ``RolloutManager``."""
    if not isinstance(registry_name, str) or not registry_name.strip():
        raise ValueError("missing args.kl0_actor_registry_name for shared Megatron rollout")
    key = (namespace, registry_name)
    if use_ray is not True and key in _LOCAL_ACTOR_REGISTRIES:
        return _LOCAL_ACTOR_REGISTRIES[key]
    if use_ray is False:
        raise RuntimeError(f"shared actor registry {namespace}/{registry_name!r} is not bound")
    if key in _RESOLVED_RAY_ACTORS:
        return _RESOLVED_RAY_ACTORS[key]

    import ray

    registry_actor = ray.get_actor(registry_name, namespace=namespace)
    handles = tuple(ray.get(registry_actor.get_actors.remote()))
    if not handles:
        raise RuntimeError(f"shared actor registry {namespace}/{registry_name!r} returned no actor handles")
    _RESOLVED_RAY_ACTORS[key] = handles
    return handles


def unbind_shared_actors(
    registry_name: str,
    *,
    namespace: str = DEFAULT_ACTOR_REGISTRY_NAMESPACE,
    use_ray: bool | None = None,
) -> None:
    """Tear down a bound local or Ray named actor registry."""
    key = (namespace, registry_name)
    _RESOLVED_RAY_ACTORS.pop(key, None)
    if key in _LOCAL_ACTOR_REGISTRIES:
        del _LOCAL_ACTOR_REGISTRIES[key]
        if use_ray is not True:
            return
    if use_ray is False:
        return

    import ray

    registry_actor = _RAY_REGISTRY_HANDLES.get(key)
    if registry_actor is None:
        registry_actor = ray.get_actor(registry_name, namespace=namespace)
    try:
        ray.kill(registry_actor, no_restart=True)
    finally:
        _RAY_REGISTRY_HANDLES.pop(key, None)


def create_shared_training_models(
    args: Any,
    pgs: Any,
    rollout_manager: Any,
    *,
    registry_name: str | None = None,
    namespace: str | None = None,
    create_training_models_fn: Callable[..., tuple[Any, Any]] | None = None,
    base_actor_cls: type | None = None,
    use_ray: bool | None = None,
) -> tuple[Any, Any]:
    """Create shared-KL0 Megatron actors via upstream ``create_training_models(actor_cls=...)``.

    Requires ``args.kl0_actor_registry_name`` (and optional ``args.kl0_actor_registry_namespace``)
    to be configured BEFORE ``create_rollout_manager(args, ...)`` deepcopies ``args``, so the
    separate ``RolloutManager`` process resolves the exact same registry. Holds a strong reference
    to the named Ray registry actor until ``unbind_shared_actors(...)`` is called.
    """
    validate_shared_ray_args(args, require_trace_dir=True)
    args_name = getattr(args, "kl0_actor_registry_name", None)
    if not isinstance(args_name, str) or not args_name.strip():
        raise ValueError(
            "args.kl0_actor_registry_name must be configured before create_rollout_manager(args, ...) "
            "so RolloutManager receives the same registry name"
        )
    if registry_name is not None and registry_name != args_name:
        raise ValueError(
            f"registry_name {registry_name!r} does not match args.kl0_actor_registry_name {args_name!r}"
        )
    args_ns = getattr(args, "kl0_actor_registry_namespace", None)
    resolved_ns = args_ns if args_ns is not None else DEFAULT_ACTOR_REGISTRY_NAMESPACE
    if namespace is not None and namespace != resolved_ns:
        raise ValueError(
            f"namespace {namespace!r} does not match args.kl0_actor_registry_namespace {resolved_ns!r}; "
            "configure args.kl0_actor_registry_namespace before create_rollout_manager(args, ...)"
        )

    factory = create_training_models_fn
    if factory is None:
        from slime.ray.placement_group import create_training_models

        factory = create_training_models

    actor_cls = create_shared_megatron_actor_cls(base_actor_cls)
    actor_model, critic_model = factory(args, pgs, rollout_manager, actor_cls=actor_cls)
    bind_shared_actors(actor_model, registry_name=args_name, namespace=resolved_ns, use_ray=use_ray)
    return actor_model, critic_model


def generate_shared_rollout(
    args: Any,
    rollout_id: int,
    data_source: Any,
    evaluation: bool = False,
) -> Any:
    """Top-level ``--rollout-function-path`` entrypoint for upstream ``RolloutManager``.

    Resolves the real shared actor handles across processes via ``args.kl0_actor_registry_name``,
    generates in EP lockstep, backfills ``Sample``s preserving original group nesting, saves
    immutable sample evidence under ``args.kl0_trace_dir``, and returns ``RolloutFnTrainOutput``
    with scalar numeric metrics only.
    """
    if evaluation:
        raise NotImplementedError("shared Megatron KL0 does not support evaluation rollouts")
    validate_shared_ray_args(args, require_trace_dir=True)

    registry_name = getattr(args, "kl0_actor_registry_name", None)
    if not isinstance(registry_name, str) or not registry_name.strip():
        raise RuntimeError(
            "shared Megatron actors are not bound: set args.kl0_actor_registry_name and call "
            "create_shared_training_models() / bind_shared_actors() before RolloutManager.generate()"
        )
    namespace = getattr(args, "kl0_actor_registry_namespace", DEFAULT_ACTOR_REGISTRY_NAMESPACE)
    actors = resolve_shared_actors(registry_name, namespace=namespace)

    continuous = bool(getattr(args, "kl0_continuous_batching", False))
    slot_capacity = int(getattr(args, "kl0_slot_capacity", 16))
    eos_ids = _resolve_eos_token_ids(args)
    seed_base = int(getattr(args, "seed", 0) or 0)
    tokenizer = _resolve_tokenizer(args)
    reward_fn = _resolve_reward_fn(args)
    trace_dir = Path(str(args.kl0_trace_dir))

    rollout_fn = make_shared_rollout_fn(
        actors,
        continuous=continuous,
        slot_capacity=slot_capacity,
        eos_token_ids=eos_ids,
        seed_base=seed_base,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        trace_dir=trace_dir,
    )
    return rollout_fn(args, rollout_id, data_source, evaluation=False)


def shared_rollout_postprocess(args: Any, rollout_id: int, rollout_data: Mapping[str, Any]) -> None:
    """Top-level ``--rollout-data-postprocess-path`` hook for pre-update shared KL0 audits."""
    version = getattr(args, "kl0_current_weight_version", None)
    if version is None:
        raise ValueError("missing args.kl0_current_weight_version for shared_rollout_postprocess")
    audit_shared_rollout_data(
        rollout_data,
        rollout_id=int(rollout_id),
        rank=int(getattr(args, "rank", 0) or 0),
        weight_version=str(version),
        strict=backend_policy(args, Backend.MEGATRON) is AuditPolicy.STRICT,
        trace_dir=getattr(args, "kl0_trace_dir", None),
    )


__all__ = [
    "DEFAULT_ACTOR_REGISTRY_NAMESPACE",
    "SHARED_POSTPROCESS_HOOK_PATH",
    "SHARED_ROLLOUT_FUNCTION_PATH",
    "bind_shared_actors",
    "configure_kl0",
    "create_shared_training_models",
    "extract_actor_handles",
    "generate_shared_rollout",
    "megatron_actor_runtime_env",
    "megatron_dispatcher_cli_args",
    "resolve_shared_actors",
    "shared_rollout_postprocess",
    "unbind_shared_actors",
    "validate_shared_ray_args",
]
