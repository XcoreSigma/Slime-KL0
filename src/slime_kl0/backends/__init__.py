"""Choose the rollout provider independently of Megatron's local decode algorithm."""

from enum import Enum


class Backend(str, Enum):
    SHARED_MEGATRON = "shared_megatron"
    SGLANG = "sglang"
    VLLM = "vllm"

    @property
    def mode(self) -> str:
        return "shared" if self is Backend.SHARED_MEGATRON else "separate"

    @property
    def strict(self) -> bool:
        return self is Backend.SHARED_MEGATRON

    def require_available(self) -> None:
        if self is Backend.VLLM:
            raise NotImplementedError("vLLM is planned. No vLLM adapter is installed.")
