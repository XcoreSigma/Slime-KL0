# Modified for Slime-KL0.
"""P0: Response-only logprob wrapper + TP=1 all_reduce skip.

Computes log-probs (and optional entropy) only on the active response rows of
each packed sequence instead of the entire prompt + padding + response tensor.
Supports both full ``[1, T, V]`` logits and P1 compact ``sparse_output`` logits,
and optionally dispatches to ``det_logprob`` (batch-size-invariant Triton kernel)
for O(1)-launch long-response / large-batch scaling.
"""
from __future__ import annotations

import functools
from typing import Any

import torch
import torch.distributed as dist

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations.megatron import get_cp_world_size, get_tp_group
from slime_kl0.megatron.integrations.slime import get_slime_loss_module, get_slime_ppo_utils, rebind_actor_logprob
from slime_kl0.megatron.training import sparse_output

_ORIG_ALL_REDUCE = None
_ORIG_GET_LOG_PROBS = None
_INSTALLED_LOG_PROBS = None


def _fast_maybe_all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, process_group) -> None:
    """Skip redundant c10d all_reduce when vocab-parallel world size is 1."""
    if process_group is not None and hasattr(process_group, "size"):
        if process_group.size() <= 1:
            return
    elif dist.is_available() and dist.is_initialized():
        if dist.get_world_size(group=process_group) <= 1:
            return
    else:
        return
    dist.all_reduce(tensor, op=op, group=process_group)


def extract_rows(
    logits_2d: torch.Tensor,
    start: int,
    end: int,
    layout: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Slice global logit rows ``[start, end)`` from full or sparse-tile logits."""
    if start >= end:
        return logits_2d.new_empty((0, logits_2d.size(-1)))
    if layout is None:
        return logits_2d[start:end]

    tile: int = layout["tile"]
    tile_to_pos: dict[int, int] = layout["tile_to_pos"]
    t0 = start // tile
    t1 = (end - 1) // tile
    p0 = tile_to_pos[t0]
    # Fast contiguous path (always holds for any contiguous span in sorted active_tiles).
    if all(tile_to_pos[t] == p0 + (t - t0) for t in range(t0, t1 + 1)):
        c_start = p0 * tile + (start % tile)
        return logits_2d[c_start : c_start + (end - start)]

    parts = []
    pos = start
    while pos < end:
        t = pos // tile
        off = pos % tile
        take = min(end - pos, tile - off)
        c_pos = tile_to_pos[t] * tile + off
        parts.append(logits_2d[c_pos : c_pos + take])
        pos += take
    return torch.cat(parts, dim=0)


def install_all_reduce_skip():
    """Patch slime.utils.ppo_utils._maybe_all_reduce to skip TP=1 no-op calls."""
    global _ORIG_ALL_REDUCE
    ppo_utils = get_slime_ppo_utils()

    if _ORIG_ALL_REDUCE is None:
        _ORIG_ALL_REDUCE = ppo_utils._maybe_all_reduce
    ppo_utils._maybe_all_reduce = _fast_maybe_all_reduce
    return _ORIG_ALL_REDUCE


def install(*, use_triton: bool | None = None):
    """Install response-only logprob computation and TP=1 all_reduce skip."""
    global _ORIG_GET_LOG_PROBS, _INSTALLED_LOG_PROBS
    loss_module = get_slime_loss_module()
    ppo_utils = get_slime_ppo_utils()

    if use_triton is None:
        use_triton = parse_bool_env("DET_TRITON_LP", False)

    triton_fn = None
    if use_triton:
        from slime_kl0.megatron.kernels import det_logprob

        triton_fn = det_logprob.calculate_log_probs_and_entropy

    # Resolve all imports and attributes BEFORE mutating any global hooks.
    orig = _ORIG_GET_LOG_PROBS or loss_module.get_log_probs_and_entropy
    install_all_reduce_skip()
    _ORIG_GET_LOG_PROBS = orig

    @functools.wraps(orig)
    def response_only(
        logits: torch.Tensor,
        *,
        args,
        unconcat_tokens: list[torch.Tensor],
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool = False,
        non_loss_data: bool = True,
        top_p_token_ids=None,
        top_p_token_offsets=None,
    ):
        cp_size = get_cp_world_size()
        if cp_size != 1 or top_p_token_ids is not None or top_p_token_offsets is not None:
            return orig(
                logits,
                args=args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                with_entropy=with_entropy,
                non_loss_data=non_loss_data,
                top_p_token_ids=top_p_token_ids,
                top_p_token_offsets=top_p_token_offsets,
            )

        assert non_loss_data and logits.dtype == torch.float32
        assert logits.ndim == 3 and logits.size(0) == 1
        logits_2d = logits.squeeze(0)
        layout = sparse_output.get_active_layout(logits_2d.size(0))

        rollout_temperature = getattr(args, "rollout_temperature", 1.0)
        tp_group = get_tp_group()
        chunk_size = args.log_probs_chunk_size
        with_entropy_grad = with_entropy and getattr(args, "entropy_coef", 0.0) != 0

        calc_fn = triton_fn if triton_fn is not None else ppo_utils.calculate_log_probs_and_entropy

        log_probs_list = []
        entropy_list = []
        offset = 0
        for tokens, total_length, response_length in zip(
            unconcat_tokens, total_lengths, response_lengths, strict=True
        ):
            end = offset + total_length
            start = end - response_length
            if response_length == 0:
                log_probs_list.append(logits_2d.new_empty((0,)))
                if with_entropy:
                    entropy_list.append(logits_2d.new_empty((0,)))
                offset += total_length
                continue
            resp_logits = extract_rows(logits_2d, start - 1, end - 1, layout)
            if rollout_temperature != 1.0:
                resp_logits = resp_logits / rollout_temperature
            resp_tokens = tokens[-response_length:].to(logits_2d.device)
            lp, ent = calc_fn(
                resp_logits,
                resp_tokens,
                tp_group,
                with_entropy=with_entropy,
                with_entropy_grad=with_entropy_grad,
                chunk_size=chunk_size,
                log_prob_keep_mask=None,
            )
            log_probs_list.append(lp.squeeze(-1))
            if with_entropy:
                entropy_list.append(ent)
            offset += total_length

        res = {"log_probs": log_probs_list}
        if with_entropy:
            res["entropy"] = entropy_list
        return torch.empty((0,), device=logits_2d.device), res

    rebind_actor_logprob(loss_module.get_log_probs_and_entropy, response_only)
    loss_module.get_log_probs_and_entropy = response_only
    _INSTALLED_LOG_PROBS = response_only
    return orig


def uninstall() -> bool:
    """Restore ``loss_module.get_log_probs_and_entropy`` and ``ppo_utils._maybe_all_reduce``."""
    global _ORIG_GET_LOG_PROBS, _ORIG_ALL_REDUCE, _INSTALLED_LOG_PROBS
    restored = False
    if _ORIG_GET_LOG_PROBS is not None:
        loss_module = get_slime_loss_module()
        rebind_actor_logprob(_INSTALLED_LOG_PROBS, _ORIG_GET_LOG_PROBS)
        if loss_module.get_log_probs_and_entropy is _INSTALLED_LOG_PROBS:
            loss_module.get_log_probs_and_entropy = _ORIG_GET_LOG_PROBS
        _INSTALLED_LOG_PROBS = None
        _ORIG_GET_LOG_PROBS = None
        restored = True
    if _ORIG_ALL_REDUCE is not None:
        ppo_utils = get_slime_ppo_utils()
        ppo_utils._maybe_all_reduce = _ORIG_ALL_REDUCE
        _ORIG_ALL_REDUCE = None
        restored = True
    return restored
