# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Deterministic MoE row bucketing for Megatron TEGroupedMLP.

Controls training and rollout expert padding independently:
- Rollout (eval) recommended: mode="active" (skip empty experts, round non-empty up to 128-multiples)
- Training recommended: mode="floor" (skip empty experts, non-empty >=256 and 128-multiple;
  avoids FC2 dgrad mismatch observed at 128-row groups on H200)
"""
from __future__ import annotations

import os
from typing import Sequence

import torch

from slime_kl0.megatron.config import parse_bool_env

stats: list[tuple[bool, list[int], list[int]]] = []


def compute_padded_sizes(counts: Sequence[int], mode: str, capacity: int) -> list[int]:
    """Compute per-expert padded row counts without dropping tokens."""
    counts_list = list(counts)
    if counts_list and max(counts_list) > capacity:
        raise AssertionError(f"Expert token count exceeded capacity: {(counts_list, capacity)}")
    if mode == "native":
        return counts_list
    if mode == "fixed":
        return [capacity] * len(counts_list)
    if mode == "cap512":
        return [512 if (counts_list and max(counts_list) <= 512) else capacity] * len(counts_list)
    if mode in ("active", "floor"):
        return [max(256 if mode == "floor" and x else 0, (x + 127) // 128 * 128) for x in counts_list]
    if mode == "bucket":
        return [max(128, (x + 127) // 128 * 128) for x in counts_list]
    raise ValueError(f"Unknown MoE padding mode: {mode}")


def build_pack_indices(counts: Sequence[int], sizes: Sequence[int], device: torch.device) -> torch.Tensor:
    """Build strictly increasing target indices preserving per-expert dispatch order."""
    lengths = torch.tensor(counts, dtype=torch.long, device="cpu")
    extra = torch.tensor(sizes, dtype=torch.long, device="cpu") - lengths
    base = extra.cumsum(0) - extra
    rows = int(lengths.sum().item())
    ix = torch.arange(rows, device="cpu") + base.repeat_interleave(lengths, output_size=rows)
    return ix.to(device)


class Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ix, total):
        ctx.save_for_backward(ix)
        return x.new_zeros((total, *x.shape[1:])).index_copy_(0, ix, x)

    @staticmethod
    def backward(ctx, dy):
        (ix,) = ctx.saved_tensors
        return dy.index_select(0, ix), None, None


class Unpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ix):
        ctx.save_for_backward(ix)
        ctx.total = len(x)
        return x.index_select(0, ix)

    @staticmethod
    def backward(ctx, dy):
        # ix is strictly increasing: no atomics or reductions are required.
        (ix,) = ctx.saved_tensors
        return dy.new_zeros((ctx.total, *dy.shape[1:])).index_copy_(0, ix, dy), None


def install(model, capacity: int, *, train_mode: str = "floor", eval_mode: str = "active"):
    from slime_kl0.megatron.integrations.megatron import get_te_grouped_mlp_cls

    TEGroupedMLP = get_te_grouped_mlp_cls()

    num_moe = sum(isinstance(m, TEGroupedMLP) for m in model.modules())
    assert num_moe >= 1, "Expected at least one TEGroupedMLP module"
    forward = TEGroupedMLP.forward

    def padded(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs):
        counts = tokens_per_expert.tolist()
        assert max(counts) <= capacity, (counts, capacity)
        mode = os.getenv("TRAIN_PAD", train_mode) if self.training else os.getenv("MOE_PAD", eval_mode)
        row_stats = parse_bool_env("ROW_STATS", False)
        if mode == "native":
            if row_stats:
                stats.append((self.training, counts, counts))
            return forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs)
        sizes = compute_padded_sizes(counts, mode, capacity)
        if row_stats:
            stats.append((self.training, counts, sizes))
        if mode in ("active", "floor"):
            # Keep dispatch order. Empty experts stay at zero, no per-expert GPU launches.
            assert self.training or not torch.is_grad_enabled()
            ix = build_pack_indices(counts, sizes, permuted_local_hidden_states.device)

            def pack(x):
                return Pack.apply(x, ix, sum(sizes))

            out, bias = forward(
                self,
                pack(permuted_local_hidden_states),
                tokens_per_expert.new_tensor(sizes),
                pack(permuted_probs),
                *args,
                **kwargs,
            )
            assert bias is None
            return Unpack.apply(out, ix), None

        def pad(x):
            return torch.cat(
                [
                    torch.cat([part, part.new_zeros((size - len(part), *part.shape[1:]))])
                    for part, size in zip(x.split(counts), sizes, strict=True)
                ]
            )

        padded_counts = tokens_per_expert.new_tensor(sizes)
        out, bias = forward(
            self,
            pad(permuted_local_hidden_states),
            padded_counts,
            pad(permuted_probs),
            *args,
            **kwargs,
        )
        assert bias is None
        return torch.cat([p[:n] for n, p in zip(counts, out.split(sizes), strict=True)]), None

    TEGroupedMLP.forward = padded
    return forward
