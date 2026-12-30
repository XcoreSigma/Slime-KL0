"""Rollout providers, training–inference architecture and engine deployment."""

from enum import Enum


class Architecture(str, Enum):
    """Whether rollout and training use the same model implementation family."""

    HOMOGENEOUS = "homogeneous"
    HETEROGENEOUS = "heterogeneous"


class EngineMode(str, Enum):
    """Number of execution engines in the current adapter."""

    SINGLE = "single"
    DUAL = "dual"


class Backend(str, Enum):
    MEGATRON = "megatron"
    SGLANG = "sglang"
    VLLM = "vllm"

    @property
    def architecture(self) -> Architecture:
        # The trainer is Megatron even when a separate service generates samples.
        if self is Backend.MEGATRON:
            return Architecture.HOMOGENEOUS
        return Architecture.HETEROGENEOUS

    @property
    def mode(self) -> EngineMode:
        return EngineMode.SINGLE if self is Backend.MEGATRON else EngineMode.DUAL

    def require_available(self) -> None:
        if self is Backend.VLLM:
            raise NotImplementedError("vLLM is planned. No vLLM adapter is installed.")
