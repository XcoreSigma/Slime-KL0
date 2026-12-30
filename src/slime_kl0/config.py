"""Select how to handle measured drift independently of how samples were produced."""

from enum import Enum

from .backends import Backend


class AuditPolicy(str, Enum):
    STRICT = "strict"
    REPORT = "report"


def resolve_policy(backend: Backend, policy: str | None = None) -> AuditPolicy:
    if policy is not None:
        return AuditPolicy(policy)
    return AuditPolicy.STRICT if backend is Backend.SHARED_MEGATRON else AuditPolicy.REPORT
