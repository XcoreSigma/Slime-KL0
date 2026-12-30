"""Single-engine execution using the training actor's Megatron instance."""

from .engine import (
    MegatronEngineAPI,
    REQUIRED_MEGATRON_KL0_SYMBOLS,
    REQUIRED_MEGATRON_KL0_VERSION,
    load_megatron_kl0,
)
from .session import (
    CollectiveSyncError,
    SharedGenerationError,
    SharedMegatronSession,
    coordinate_preflight,
    shared_megatron,
)

__all__ = [
    "CollectiveSyncError",
    "MegatronEngineAPI",
    "REQUIRED_MEGATRON_KL0_SYMBOLS",
    "REQUIRED_MEGATRON_KL0_VERSION",
    "SharedGenerationError",
    "SharedMegatronSession",
    "coordinate_preflight",
    "load_megatron_kl0",
    "shared_megatron",
]
