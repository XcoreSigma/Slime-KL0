"""Select how to handle measured drift independently of how samples were produced."""

from enum import Enum

from .backends import Backend


class AuditPolicy(str, Enum):
    STRICT = "strict"
    REPORT = "report"


def resolve_policy(backend: Backend | str, policy: str | None = None) -> AuditPolicy:
    backend = Backend(backend)
    backend.require_available()
    if policy is not None:
        return AuditPolicy(policy)
    return AuditPolicy.STRICT if backend is Backend.MEGATRON else AuditPolicy.REPORT
