"""Single-engine execution using the training actor's Megatron instance."""

from .session import (
    CollectiveSyncError,
    SharedGenerationError,
    SharedMegatronSession,
    coordinate_preflight,
    shared_megatron,
)

__all__ = [
    "CollectiveSyncError",
    "SharedGenerationError",
    "SharedMegatronSession",
    "coordinate_preflight",
    "shared_megatron",
]
