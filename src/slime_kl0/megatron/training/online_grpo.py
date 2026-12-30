# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Two independent GRPO candidate groups with deterministic response-derived proxy rewards."""
from __future__ import annotations

import json
import os

from slime_kl0.megatron.integrations.megatron import RuntimeContext


def edit_distance(text: str, label: str) -> int:
    prev = list(range(len(label) + 1))
    for i, c in enumerate(text, 1):
        row = [i]
        for j, d in enumerate(label, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (c != d)))
        prev = row
    return prev[-1]


def prepare_groups(tok, steps: int, *, prompt_len: int = 2051, data_path: str | None = None):
    path = data_path or os.getenv("PROMPT_DATA", "/workspace/data/dapo-math-17k.jsonl")
    with open(path) as f:
        items = [json.loads(next(f)) for _ in range(steps * 2 + 48)]
    examples = "\n\n".join(x["prompt"][0]["content"] + "\n" + x["label"] for x in items[steps * 2 :])
    result = []
    for item in items[: steps * 2]:
        ids = tok.tokenize(examples + "\n\n" + item["prompt"][0]["content"])
        assert len(ids) > prompt_len and len(tok.tokenize(item["prompt"][0]["content"])) < prompt_len
        result.append((ids[-prompt_len:], item["label"]))
    return result


def draw_group(ctx: RuntimeContext, step: int, groups, tok, sample, n: int):
    import torch
    import torch.distributed as dist

    from slime_kl0.megatron.rollout.sampling import sample_step

    traces = []
    outputs = []
    for gid in range(step * 2, step * 2 + 2):
        prompt, label = groups[gid]
        seed = 4242 + gid * ctx.world_size + ctx.rank
        got = sample_step(
            ctx.model,
            sample,
            prompt,
            seed,
            n,
            ctx.save,
            gid,
            sm=ctx.sm,
            data_iterator_cls=ctx.data_iterator_cls,
            args=ctx.args,
        )
        ids = got[0][-n:].tolist()
        text = tok.detokenize(ids).strip()
        reward = -edit_distance(text, label)
        scores = [None] * ctx.world_size
        dist.all_gather_object(scores, reward)
        r = torch.tensor(scores, dtype=torch.float32)
        advantage = (r - r.mean()) / (r.std() + 1e-6)
        spread = sum((ctx.world_size * s - sum(scores)) ** 2 for s in scores)
        traces.append(
            dict(
                group=gid,
                seed=seed,
                label=label,
                ids=ids,
                decoded=text,
                scores=scores,
                spread=spread,
                advantage=advantage.tolist(),
                prompt=ctx.digest(got[0][:-n]),
                sampled=ctx.digest(got[1]),
                logits=ctx.digest(got[2]),
            )
        )
        outputs.append(got)
    selected = max(range(2), key=lambda i: traces[i]["spread"])
    assert traces[selected]["spread"] > 0
    ctx.save(f"groups{step}", dict(groups=traces, selected=selected))
    print("ONLINE", step, ctx.rank, selected, traces[selected]["scores"], flush=True)
    return outputs[selected], traces[selected]["advantage"][ctx.rank]
