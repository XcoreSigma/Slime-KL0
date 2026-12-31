"""Slime/Ray integration adapters for shared Megatron rollout and dual-engine audits."""

from .dual_engine import (
    DualEngineAuditActorMixin,
    DualEngineAuditError,
    DualEngineAuditRecorder,
    DualEngineAuditReport,
    create_dual_engine_audit_actor_cls,
    make_rollout_data_postprocess_hook,
    make_rollout_sample_hook,
)
from .entrypoint import (
    configure_kl0,
    megatron_actor_runtime_env,
    megatron_dispatcher_cli_args,
)
from .options import add_kl0_arguments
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
    "DualEngineAuditActorMixin",
    "DualEngineAuditError",
    "DualEngineAuditRecorder",
    "DualEngineAuditReport",
    "RayActorCoordinator",
    "RolloutAuditReport",
    "SharedAuditError",
    "SharedMegatronActorMixin",
    "add_kl0_arguments",
    "apply_trace_to_sample",
    "configure_kl0",
    "create_dual_engine_audit_actor_cls",
    "create_shared_megatron_actor_cls",
    "extract_prompt_tokens",
    "from_sample",
    "make_rollout_data_postprocess_hook",
    "make_rollout_sample_hook",
    "make_shared_rollout_fn",
    "make_shared_rollout_postprocess_hook",
    "megatron_actor_runtime_env",
    "megatron_dispatcher_cli_args",
    "plan_continuous_ep_shards",
    "plan_fixed_ep_shards",
    "training_traces_from_rollout_data",
]
