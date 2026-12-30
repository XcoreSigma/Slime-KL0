# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Rollout scope helpers. Trainer always uses stock full-sequence forward."""
from __future__ import annotations

import os

import torch

from slime_kl0.megatron.audit.kl0 import bits_diff
from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations.slime import forward_packed_batch, prepare_packed_batch
from slime_kl0.megatron.rollout.cache.compact_dsa import CompactDSA
from slime_kl0.megatron.rollout.cache.dsa_cache import RolloutCache
from slime_kl0.megatron.rollout.cache.kda_cache import KdaRollout


def sample_step(model, sample, prompt, seed, n, save, i, *, sm=None, data_iterator_cls=None, args=None):
    tile = int(os.getenv("TILE", "128"))
    model.eval()
    compact = parse_bool_env("FAST", True)
    if compact and os.getenv("FAST") is not None:
        assert tile == 128 and not os.getenv("KDA_MODE") and not parse_bool_env("FIXED", False)
    if tile == 0:
        return sample(prompt, seed)
    if i == 0 and parse_bool_env("PROBE", False):
        baseline = sample(prompt, seed)
        for size in (1, 16, 32, 64, 128):
            with RolloutCache(model, size, diagnose=True) as cache:
                got = sample(prompt, seed)
            diff = dict(
                zip(
                    ("tokens", "logprobs", "logits"),
                    (bits_diff(a, b) for a, b in zip(got, baseline)),
                )
            )
            print("ALIGNMENT", size, diff, flush=True)
            diff["layers"] = cache.summary(len(prompt), n)
            save(f"probe{size}", diff)
    diagnose = parse_bool_env("CHECK_LAYERS", False)
    if os.getenv("KDA_MODE") == "off":
        with RolloutCache(model, tile, diagnose=diagnose) as cache:
            got = sample(prompt, seed)
        save(
            f"cache{i}",
            dict(tile=tile, prompt=len(prompt), generated=n, layers=cache.summary(len(prompt), n)),
        )
        return got
    dsa = CompactDSA if compact else RolloutCache
    with dsa(model, tile, diagnose=diagnose) as cache, KdaRollout(model, tile, diagnose, compact) as kda:
        got = sample(prompt, seed)
    result = dict(
        compact=compact,
        tile=tile,
        prompt=len(prompt),
        generated=n,
        layers=cache.summary(len(prompt), n),
        kda=kda.report,
    )
    for stats in kda.report.values():
        assert stats["prefill"] == len(prompt) and stats["decode"] == n - 1
        assert stats["max_rows"] <= 64 and stats["committed"] == (len(prompt) + n - 1) // 64
        assert stats["checked"] == n * int(diagnose)
    if parse_bool_env("SHADOW", False):
        assert sm is not None and data_iterator_cls is not None and args is not None
        with torch.no_grad():
            result["shadow"] = shadow_check(model, got, n, sm=sm, data_iterator_cls=data_iterator_cls, args=args)
    save(f"cache{i}", result)
    return got


def shadow_check(model, got, n, *, sm, data_iterator_cls, args):
    tokens, _, rows = got
    diffs = []
    for j in range(n):
        prefix = tokens[: len(tokens) - n + j]
        batch = dict(
            tokens=[prefix],
            total_lengths=[len(prefix)],
            response_lengths=[1],
            loss_masks=[torch.ones(1, device="cuda", dtype=torch.int)],
        )
        data = prepare_packed_batch(sm, data_iterator_cls, args, batch)
        out = forward_packed_batch(model, data)
        other = out[0, len(prefix) - 1].float()
        diffs.append(int((other.view(torch.int32) != rows[j].view(torch.int32)).sum()))
    return diffs
