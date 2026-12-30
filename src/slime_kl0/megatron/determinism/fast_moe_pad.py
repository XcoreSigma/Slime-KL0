# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Fast eval-path wrapper for fixed_moe (TEGroupedMLP) eliminating H2D/D2H roundtrips and autograd overhead.

Preserves bit-exact ``TRAIN_PAD=floor`` behavior during training and ``MOE_PAD=active``
during eval/decode, while avoiding ``tokens_per_expert.new_tensor(sizes)`` -> ``.tolist()``
roundtrips and reusing pre-allocated pack buffers during eval decode.
"""
from __future__ import annotations

import os
import torch

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.determinism import fixed_moe
from slime_kl0.megatron.determinism.fixed_moe import Pack, Unpack, compute_padded_sizes


def install_fast(
    model,
    capacity: int = 2048,
    *,
    train_mode: str | None = None,
    eval_mode: str | None = None,
):
    """Drop-in replacement for ``fixed_moe.install`` with zero-alloc fast eval path."""
    from slime_kl0.megatron.integrations.megatron import get_te_grouped_mlp_cls

    TEGroupedMLP = get_te_grouped_mlp_cls()

    num_moe = sum(isinstance(m, TEGroupedMLP) for m in model.modules())
    assert num_moe >= 1, "Expected at least one TEGroupedMLP module"
    orig_forward = TEGroupedMLP.forward
    _buf_cache: dict[tuple, torch.Tensor] = {}

    def _get_zero_buf(key, shape, dtype, device):
        buf = _buf_cache.get(key)
        if (
            buf is None
            or buf.shape[0] < shape[0]
            or buf.shape[1:] != shape[1:]
            or buf.dtype != dtype
            or buf.device != device
        ):
            cap_rows = max(shape[0], 4096)
            buf = torch.zeros((cap_rows, *shape[1:]), dtype=dtype, device=device)
            _buf_cache[key] = buf
        view = buf[: shape[0]]
        view.zero_()
        return view

    def padded(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs):
        counts = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
        mode = (
            (train_mode or os.getenv("TRAIN_PAD", "floor"))
            if self.training
            else (eval_mode or os.getenv("MOE_PAD", "active"))
        )
        row_stats = parse_bool_env("ROW_STATS", False)
        if mode == "native":
            if row_stats:
                fixed_moe.stats.append((self.training, counts, counts))
            return orig_forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs)
        sizes = compute_padded_sizes(counts, mode, capacity)
        if row_stats:
            fixed_moe.stats.append((self.training, counts, sizes))

        if mode in ("active", "floor"):
            dev = permuted_local_hidden_states.device
            total = sum(sizes)
            rows = len(permuted_local_hidden_states)
            lengths = torch.tensor(counts, dtype=torch.long, device="cpu")
            extra = torch.tensor(sizes, dtype=torch.long, device="cpu") - lengths
            base = extra.cumsum(0) - extra
            if not self.training and not torch.is_grad_enabled():
                ix = (torch.arange(rows, device="cpu") + base.repeat_interleave(lengths, output_size=rows)).to(
                    dev, non_blocking=True
                )
                x_pack = _get_zero_buf(
                    "x", (total, *permuted_local_hidden_states.shape[1:]), permuted_local_hidden_states.dtype, dev
                )
                x_pack.index_copy_(0, ix, permuted_local_hidden_states)
                p_pack = _get_zero_buf("p", (total, *permuted_probs.shape[1:]), permuted_probs.dtype, dev)
                p_pack.index_copy_(0, ix, permuted_probs)
                sizes_arg = (
                    torch.tensor(sizes, dtype=torch.long, device=dev)
                    if getattr(self, "_use_grouped_tensor", False)
                    else torch.tensor(sizes, dtype=torch.long, device="cpu")
                )
                out, bias = orig_forward(self, x_pack, sizes_arg, p_pack, *args, **kwargs)
                assert bias is None
                return out.index_select(0, ix), None

            ix = (torch.arange(rows, device="cpu") + base.repeat_interleave(lengths, output_size=rows)).to(dev)
            out, bias = orig_forward(
                self,
                Pack.apply(permuted_local_hidden_states, ix, total),
                tokens_per_expert.new_tensor(sizes),
                Pack.apply(permuted_probs, ix, total),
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
        out, bias = orig_forward(self, pad(permuted_local_hidden_states), padded_counts, pad(permuted_probs), *args, **kwargs)
        assert bias is None
        return torch.cat([p[:n] for n, p in zip(counts, out.split(sizes), strict=True)]), None

    TEGroupedMLP.forward = padded
    return orig_forward
