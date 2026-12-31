"""Strict top-level loader for the optional ``megatron-kl0==0.2.0`` engine package."""

from __future__ import annotations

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


def load_megatron_kl0() -> MegatronEngineAPI:
    """Load and validate the agreed top-level ``megatron_kl0`` 0.2.0 API.

    Fails closed with an actionable ``ImportError`` when ``megatron_kl0`` is missing,
    mismatched in version, or lacking required top-level symbols/methods. Never swallows
    unrelated runtime or import failures inside an installed ``megatron_kl0`` package.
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

    # Older builds also report 0.2.0 but silently ignore the MoE environment switches.
    for key, option, supported in (
        ("MOE_DISPATCHER", "deepep", "VALID_MOE_DISPATCHERS"),
        ("MOE_EXPERT_GEMM", "deepgemm", "VALID_MOE_EXPERT_GEMMS"),
    ):
        if os.getenv(key, "").strip().lower() == option and option not in getattr(mod, supported, ()):
            raise ImportError(f"{key}={option} requires a Megatron-KL0 build with {supported}")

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
    )


__all__ = [
    "MegatronEngineAPI",
    "REQUIRED_MEGATRON_KL0_SYMBOLS",
    "REQUIRED_MEGATRON_KL0_VERSION",
    "load_megatron_kl0",
]
