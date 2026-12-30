"""Rollout providers and the engine architecture each provider uses."""

from enum import Enum


class EngineMode(str, Enum):
    SINGLE = "single"
    DUAL = "dual"


class Backend(str, Enum):
    MEGATRON = "megatron"
    SGLANG = "sglang"
    VLLM = "vllm"

    @property
    def mode(self) -> EngineMode:
        return EngineMode.SINGLE if self is Backend.MEGATRON else EngineMode.DUAL

    def require_available(self) -> None:
        if self is Backend.VLLM:
            raise NotImplementedError("vLLM is planned. No vLLM adapter is installed.")
