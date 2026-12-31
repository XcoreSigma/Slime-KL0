"""Strict top-level loader for the optional ``megatron-kl0==0.2.0`` engine package."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
import os
import sys
from typing import Any

REQUIRED_MEGATRON_KL0_VERSION = "0.2.0"
REQUIRED_MEGATRON_KL0_SYMBOLS = (
    "KL0Config",
    "RuntimeContext",
    "KL0Engine",
    "RolloutRequest",
    "make_request_seed",
    "reset_cpu_sync_group",
)
_REQUIRED_ENGINE_METHODS = ("open", "close", "generate", "generate_continuous")

VALID_MOE_DISPATCHERS = ("alltoall", "deepep")
VALID_MOE_EXPERT_GEMMS = ("te", "deepgemm")
DEFAULT_MOE_DISPATCHER = "deepep"
DEFAULT_MOE_EXPERT_GEMM = "deepgemm"
COMPAT_MOE_DISPATCHER = "alltoall"
COMPAT_MOE_EXPERT_GEMM = "te"


@dataclass(frozen=True)
class MegatronEngineAPI:
    """Validated top-level symbols imported from ``megatron_kl0``."""

    KL0Config: Any
    RuntimeContext: Any
    KL0Engine: Any
    RolloutRequest: Any
    make_request_seed: Any
    reset_cpu_sync_group: Any
    version: str | None = None
    VALID_MOE_DISPATCHERS: tuple[str, ...] = ()
    VALID_MOE_EXPERT_GEMMS: tuple[str, ...] = ()
    DEFAULT_MOE_DISPATCHER: str | None = None
    DEFAULT_MOE_EXPERT_GEMM: str | None = None
    megatron_dispatcher_args: Any = None
    configure_deepgemm_jit_cache: Any = None


def resolve_effective_moe_backends(env: Mapping[str, str] | None = None) -> tuple[str, str, bool, bool]:
    """Resolve effective ``(moe_dispatcher, moe_expert_gemm, disp_explicit, gemm_explicit)`` from env.

    High-performance homogeneous runs default to ``deepep`` + ``deepgemm``.
    ``KL0_PRESET=compat`` and ``ROLLOUT_BACKEND=native_train`` default to ``alltoall`` + ``te``.
    Independent single-variable overrides are respected, and invalid combinations fail closed.
    """
    src = os.environ if env is None else env
    preset = str(src.get("KL0_PRESET", "default") or "default").strip().lower()
    if preset not in ("default", "compat"):
        raise ValueError(f"Unsupported KL0_PRESET: {preset!r} (expected 'default' or 'compat')")
    rollout_backend = str(src.get("ROLLOUT_BACKEND", "") or "").strip().lower()
    compat_defaults = preset == "compat" or rollout_backend == "native_train"
    default_disp = COMPAT_MOE_DISPATCHER if compat_defaults else DEFAULT_MOE_DISPATCHER
    default_gemm = COMPAT_MOE_EXPERT_GEMM if compat_defaults else DEFAULT_MOE_EXPERT_GEMM

    raw_disp = str(src.get("MOE_DISPATCHER", "") or "").strip().lower()
    raw_gemm = str(src.get("MOE_EXPERT_GEMM", "") or "").strip().lower()
    disp = raw_disp or default_disp
    gemm = raw_gemm or default_gemm

    if disp not in VALID_MOE_DISPATCHERS:
        raise ValueError(
            f"Unsupported MOE_DISPATCHER: {disp!r} (expected one of {VALID_MOE_DISPATCHERS})"
        )
    if gemm not in VALID_MOE_EXPERT_GEMMS:
        raise ValueError(
            f"Unsupported MOE_EXPERT_GEMM: {gemm!r} (expected one of {VALID_MOE_EXPERT_GEMMS})"
        )
    if rollout_backend == "native_train" and gemm != "te":
        raise ValueError(
            "ROLLOUT_BACKEND=native_train bypasses KL0 expert patches and requires MOE_EXPERT_GEMM=te"
        )
    return disp, gemm, bool(raw_disp), bool(raw_gemm)


def _missing_engine_error() -> ImportError:
    return ImportError(
        f"The shared Megatron backend requires 'megatron-kl0[runtime]=={REQUIRED_MEGATRON_KL0_VERSION}', "
        "but 'megatron_kl0' is not installed. Install megatron-kl0[runtime]==0.2.0 (or pip install "
        "'slime-kl0[megatron]' with local packages/wheels)."
    )


def _resolve_engine_version(mod: Any) -> str | None:
    mod_version = getattr(mod, "__version__", None)
    if mod_version is not None:
        return str(mod_version)
    if getattr(mod, "__file__", None) is not None:
        try:
            return importlib.metadata.version("megatron-kl0")
        except importlib.metadata.PackageNotFoundError:
            return None
    return None


def _check_moe_capabilities(mod: Any, *, env: Mapping[str, str] | None = None) -> None:
    """Fail closed when an older 0.2.0 megatron-kl0 build lacks requested or default MoE capabilities."""
    disp, gemm, disp_explicit, gemm_explicit = resolve_effective_moe_backends(env)
    valid_disps = tuple(getattr(mod, "VALID_MOE_DISPATCHERS", ()) or ())
    valid_gemms = tuple(getattr(mod, "VALID_MOE_EXPERT_GEMMS", ()) or ())
    mod_default_disp = getattr(mod, "DEFAULT_MOE_DISPATCHER", None)
    mod_default_gemm = getattr(mod, "DEFAULT_MOE_EXPERT_GEMM", None)

    if disp == "deepep":
        if "deepep" not in valid_disps:
            raise ImportError(
                "Installed 'megatron-kl0==0.2.0' build does not advertise DeepEP support "
                "(missing 'deepep' in VALID_MOE_DISPATCHERS). Upgrade Megatron-KL0, or explicitly "
                "select the compatible fallback with MOE_DISPATCHER=alltoall MOE_EXPERT_GEMM=te "
                "(or KL0_PRESET=compat)."
            )
        if not disp_explicit and mod_default_disp != "deepep":
            raise ImportError(
                "Installed 'megatron-kl0==0.2.0' build does not default to DeepEP "
                f"(DEFAULT_MOE_DISPATCHER={mod_default_disp!r}). Upgrade Megatron-KL0 to a build "
                "supporting the default DeepEP + DeepGEMM policy, or set MOE_DISPATCHER explicitly "
                "(e.g. MOE_DISPATCHER=alltoall or KL0_PRESET=compat)."
            )

    if gemm == "deepgemm":
        if "deepgemm" not in valid_gemms:
            raise ImportError(
                "Installed 'megatron-kl0==0.2.0' build does not advertise DeepGEMM support "
                "(missing 'deepgemm' in VALID_MOE_EXPERT_GEMMS). Upgrade Megatron-KL0, or explicitly "
                "select the compatible fallback with MOE_EXPERT_GEMM=te (or KL0_PRESET=compat)."
            )
        if not gemm_explicit and mod_default_gemm != "deepgemm":
            raise ImportError(
                "Installed 'megatron-kl0==0.2.0' build does not default to DeepGEMM "
                f"(DEFAULT_MOE_EXPERT_GEMM={mod_default_gemm!r}). Upgrade Megatron-KL0 to a build "
                "supporting the default DeepEP + DeepGEMM policy, or set MOE_EXPERT_GEMM explicitly "
                "(e.g. MOE_EXPERT_GEMM=te or KL0_PRESET=compat)."
            )


def load_megatron_kl0() -> MegatronEngineAPI:
    """Load and validate the agreed top-level ``megatron_kl0`` 0.2.0 API.

    Fails closed with an actionable ``ImportError`` when ``megatron_kl0`` is missing,
    mismatched in version, lacking required top-level symbols/methods, or built without
    the effective MoE dispatcher / expert GEMM capability. Never swallows unrelated
    runtime or import failures inside an installed ``megatron_kl0`` package.
    """
    if "megatron_kl0" in sys.modules:
        mod = sys.modules["megatron_kl0"]
        if mod is None:
            raise _missing_engine_error()
    else:
        if importlib.util.find_spec("megatron_kl0") is None:
            raise _missing_engine_error()
        try:
            mod = importlib.import_module("megatron_kl0")
        except ModuleNotFoundError as exc:
            if exc.name == "megatron_kl0":
                raise _missing_engine_error() from exc
            raise

    version = _resolve_engine_version(mod)
    if version is not None and version != REQUIRED_MEGATRON_KL0_VERSION:
        raise ImportError(
            f"The shared Megatron backend requires 'megatron-kl0=={REQUIRED_MEGATRON_KL0_VERSION}', "
            f"but found 'megatron-kl0=={version}'. Install megatron-kl0[runtime]=={REQUIRED_MEGATRON_KL0_VERSION}."
        )

    missing = [name for name in REQUIRED_MEGATRON_KL0_SYMBOLS if getattr(mod, name, None) is None]
    if missing:
        raise ImportError(
            f"Installed 'megatron_kl0' is incompatible with 'megatron-kl0=={REQUIRED_MEGATRON_KL0_VERSION}': "
            f"missing top-level symbol(s): {', '.join(missing)}."
        )

    _check_moe_capabilities(mod)

    engine_cls = getattr(mod, "KL0Engine")
    missing_methods = [m for m in _REQUIRED_ENGINE_METHODS if not callable(getattr(engine_cls, m, None))]
    if missing_methods:
        raise ImportError(
            f"Installed 'megatron_kl0.KL0Engine' is incompatible with 'megatron-kl0=={REQUIRED_MEGATRON_KL0_VERSION}': "
            f"missing method(s): {', '.join(missing_methods)}."
        )

    return MegatronEngineAPI(
        KL0Config=getattr(mod, "KL0Config"),
        RuntimeContext=getattr(mod, "RuntimeContext"),
        KL0Engine=engine_cls,
        RolloutRequest=getattr(mod, "RolloutRequest"),
        make_request_seed=getattr(mod, "make_request_seed"),
        reset_cpu_sync_group=getattr(mod, "reset_cpu_sync_group"),
        version=version,
        VALID_MOE_DISPATCHERS=tuple(getattr(mod, "VALID_MOE_DISPATCHERS", ()) or ()),
        VALID_MOE_EXPERT_GEMMS=tuple(getattr(mod, "VALID_MOE_EXPERT_GEMMS", ()) or ()),
        DEFAULT_MOE_DISPATCHER=getattr(mod, "DEFAULT_MOE_DISPATCHER", None),
        DEFAULT_MOE_EXPERT_GEMM=getattr(mod, "DEFAULT_MOE_EXPERT_GEMM", None),
        megatron_dispatcher_args=getattr(mod, "megatron_dispatcher_args", None),
        configure_deepgemm_jit_cache=getattr(mod, "configure_deepgemm_jit_cache", None),
    )


__all__ = [
    "COMPAT_MOE_DISPATCHER",
    "COMPAT_MOE_EXPERT_GEMM",
    "DEFAULT_MOE_DISPATCHER",
    "DEFAULT_MOE_EXPERT_GEMM",
    "MegatronEngineAPI",
    "REQUIRED_MEGATRON_KL0_SYMBOLS",
    "REQUIRED_MEGATRON_KL0_VERSION",
    "VALID_MOE_DISPATCHERS",
    "VALID_MOE_EXPERT_GEMMS",
    "load_megatron_kl0",
    "resolve_effective_moe_backends",
]
