"""Slime/Ray integration adapters for shared Megatron rollout and dual-engine audits."""

from .dual_engine import (
    DualEngineAuditError,
    DualEngineAuditRecorder,
    DualEngineAuditReport,
    make_rollout_data_postprocess_hook,
    make_rollout_sample_hook,
)
from .samples import (
    apply_trace_to_sample,
    extract_prompt_tokens,
    from_sample,
    training_traces_from_rollout_data,
)
from .shared_actor import (
    RolloutAuditReport,
    SharedAuditError,
    SharedMegatronActorMixin,
    create_shared_megatron_actor_cls,
    make_shared_rollout_fn,
    make_shared_rollout_postprocess_hook,
)
from .sync import (
    CollectiveSyncError,
    RayActorCoordinator,
    plan_continuous_ep_shards,
    plan_fixed_ep_shards,
)

__all__ = [
    "CollectiveSyncError",
    "DualEngineAuditError",
    "DualEngineAuditRecorder",
    "DualEngineAuditReport",
    "RayActorCoordinator",
    "RolloutAuditReport",
    "SharedAuditError",
    "SharedMegatronActorMixin",
    "apply_trace_to_sample",
    "create_shared_megatron_actor_cls",
    "extract_prompt_tokens",
    "from_sample",
    "make_rollout_data_postprocess_hook",
    "make_rollout_sample_hook",
    "make_shared_rollout_fn",
    "make_shared_rollout_postprocess_hook",
    "plan_continuous_ep_shards",
    "plan_fixed_ep_shards",
    "training_traces_from_rollout_data",
]
