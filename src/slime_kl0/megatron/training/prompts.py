# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Prompt loading helpers for natural DAPO windows and fixed-length E2E pools."""
from __future__ import annotations

import hashlib
from itertools import islice
import json
import os
from pathlib import Path
from typing import Callable, Iterable

from slime_kl0.megatron.config import parse_bool_env


def build_natural_prompts(tok, rank: int, steps: int, save, *, world_size: int = 4, data_path: str | None = None):
    lengths = (2043, 2051, 2165, 2177)
    rows, meta = [], []
    src = Path(data_path or os.getenv("PROMPT_DATA", "/workspace/data/dapo-math-17k.jsonl"))
    with src.open() as stream:
        for step in range(steps):
            for r in range(world_size):
                window = list(islice(stream, 48))
                if r != rank:
                    continue
                assert len(window) == 48
                texts = [json.loads(line)["prompt"][0]["content"] for line in window]
                count = lengths[
                    (rank + (step // 4 if (parse_bool_env("BENCH", False) or parse_bool_env("MIRROR", False)) else step))
                    % 4
                ]
                seq = tok.tokenize("\n\n".join(texts))
                assert len(seq) >= count
                rows.append(seq[:count])
                meta.append(
                    dict(
                        first_line=(step * world_size + rank) * 48 + 1,
                        lines=48,
                        length=count,
                        sha256=hashlib.sha256("".join(window).encode()).hexdigest(),
                    )
                )
    save("inputs", meta)
    return rows


def build_prompt_pool(
    raw_lines: Iterable[str],
    encode_fn: Callable[[str], list[int]],
    prompt_len: int,
    min_prompts: int = 512,
) -> list[list[int]]:
    """Build ``min_prompts`` fixed-length prompts from JSONL lines with non-empty validation."""
    if prompt_len <= 0:
        raise ValueError(f"PROMPT_LEN must be positive, got {prompt_len}")
    if min_prompts <= 0:
        raise ValueError(f"min_prompts must be positive, got {min_prompts}")

    target_seed_tokens = max(70, min_prompts) * prompt_len
    pool: list[int] = []
    for line in raw_lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        pool.extend(encode_fn(obj["prompt"][0]["content"]))
        if len(pool) >= target_seed_tokens:
            break
    if not pool:
        raise ValueError("prompt_data yielded zero tokens; cannot construct E2E prompts")

    needed_tokens = (min_prompts + 8) * prompt_len
    while len(pool) < needed_tokens:
        pool.extend(pool[: min(len(pool), 64 * prompt_len)])
    return [pool[i * prompt_len : (i + 1) * prompt_len] for i in range(min_prompts)]
