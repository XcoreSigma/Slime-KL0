# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Staggered response budgets on EP4 with optional rank-swap verification."""
from __future__ import annotations

import torch
import torch.distributed as dist

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations.megatron import RuntimeContext
from slime_kl0.megatron.integrations.slime import forward_packed_batch, prepare_packed_batch
from slime_kl0.megatron.rollout.sampling import sample_step


def _gather(x, world_size: int):
    results = [None] * world_size
    dist.all_gather_object(results, x)
    return results


@torch.no_grad()
def _idle_forward(ctx: RuntimeContext, make_batch, steps: int):
    # Other ranks are still generating. Participate in EP collectives without advancing cache.
    if steps == 0:
        return
    assert not ctx.model.training
    ids = torch.zeros(16, device="cuda", dtype=torch.long)
    data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, ctx.args, make_batch(ids, 1))
    for _ in range(steps):
        forward_packed_batch(ctx.model, data)


def run_flex_step(ctx: RuntimeContext, step: int, prompt, sample, make_batch, budgets=(9, 16, 24, 32)):
    prompts = _gather(prompt, ctx.world_size)

    def one(request_id: int, prefix: str):
        n = budgets[(request_id + 2 * step) % len(budgets)]

        def draw(p, seed):
            return sample(p, seed, count=n)

        def capture(key, data):
            ctx.save(prefix + key, data)

        got = sample_step(
            ctx.model,
            draw,
            prompts[request_id],
            4242 + request_id + ctx.world_size * step,
            n,
            capture,
            step,
            sm=ctx.sm,
            data_iterator_cls=ctx.data_iterator_cls,
            args=ctx.args,
        )
        _idle_forward(ctx, make_batch, max(budgets) - n)
        keys = dict(
            request=request_id,
            step=step,
            length=n,
            idle=max(budgets) - n,
            tokens=ctx.digest(got[0]),
            logp=ctx.digest(got[1]),
            logits=ctx.digest(got[2]),
        )
        ctx.save(f"{prefix}request{step}", keys)
        return got, keys

    main, info = one(ctx.rank, "")
    original = _gather(info, ctx.world_size)
    if parse_bool_env("REORDER", False):
        dst = (ctx.rank + 1 + step) % ctx.world_size
        _, other = one(dst, "moved")
        assert original[dst] == other, (original[dst], other)
        print("ORDER_OK", ctx.rank, step, dst, flush=True)
    return main
