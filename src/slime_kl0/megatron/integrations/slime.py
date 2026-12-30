"""Adapters for slime batch packing, forward invocation, and loss/logprob modules."""
from __future__ import annotations

import sys
from typing import Any

DEFAULT_BATCH_KEYS = (
    "tokens",
    "total_lengths",
    "response_lengths",
    "loss_masks",
    "multimodal_train_inputs",
)


def get_slime_model_module():
    from slime.backends.megatron_utils import model as sm

    return sm


def get_slime_loss_module():
    from slime.backends.megatron_utils import loss as loss_module

    return loss_module


def rebind_actor_logprob(previous, replacement):
    """Match the direct import used by MegatronTrainRayActor.compute_log_prob."""
    actor = sys.modules.get("slime.backends.megatron_utils.actor")
    if actor is not None and getattr(actor, "get_log_probs_and_entropy", None) is previous:
        actor.get_log_probs_and_entropy = replacement


def get_slime_ppo_utils():
    from slime.utils import ppo_utils

    return ppo_utils


def get_slime_logprob_fn():
    return get_slime_ppo_utils().calculate_log_probs_and_entropy


def prepare_packed_batch(
    sm: Any,
    data_iterator_cls: Any,
    args: Any,
    raw_batch: dict[str, Any],
    *,
    batch_indices: list[list[int]] | None = None,
    keys: tuple[str, ...] = DEFAULT_BATCH_KEYS,
) -> dict[str, Any]:
    """Pack a raw token/length batch into Megatron ``packed_seq_params`` via ``slime``."""
    indices = [[0]] if batch_indices is None else batch_indices
    return sm.get_batch(
        data_iterator_cls(raw_batch, indices),
        list(keys),
        args.data_pad_size_multiplier,
        args.allgather_cp,
    )


def forward_packed_batch(model: Any, packed_data: dict[str, Any]) -> Any:
    """Execute Megatron model forward on a ``prepare_packed_batch`` payload."""
    return model(
        input_ids=packed_data["tokens"],
        position_ids=None,
        attention_mask=None,
        labels=None,
        packed_seq_params=packed_data["packed_seq_params"],
        loss_mask=packed_data["full_loss_masks"],
    )
