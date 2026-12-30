"""Fixed-length rollout on the training actor's existing Megatron model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..audit import Trace

if TYPE_CHECKING:
    from slime_kl0.megatron import KL0Config
    from slime_kl0.megatron.integrations.megatron import RuntimeContext


@contextmanager
def shared_megatron(ctx: RuntimeContext, config: KL0Config):
    """Keep one patch installation across rollout, replay and optimizer steps.

    All expert-parallel ranks must enter and generate in lockstep. The caller
    owns distributed initialization, training, policy versions and teardown.
    """
    from slime_kl0.megatron import install_kl0
    from slime_kl0.megatron.rollout.backends import run_rollout

    if config.rollout_backend not in ("seq", "batched_eager", "piecewise_graph"):
        raise ValueError("expected a Megatron generation backend")
    if ctx.args.tensor_model_parallel_size != 1 or ctx.args.rollout_temperature != 1:
        raise ValueError("shared rollout requires TP=1 and temperature=1")
    model = ctx.model
    active = False

    def generate(prompts: Mapping[str, Sequence[int]], *, weight_version: str,
                 response_length: int, seed: int) -> list[Trace]:
        if not active or ctx.model is not model:
            raise RuntimeError("shared model is no longer active")
        if not prompts or type(response_length) is not int or response_length < 1:
            raise ValueError("expected prompts and a positive response length")
        if not isinstance(weight_version, str) or not weight_version.strip():
            raise ValueError("missing weight_version")
        items = [(key, tuple(prompt)) for key, prompt in prompts.items()]
        for key, prompt in items:
            if not isinstance(key, str) or not key.strip() or not prompt:
                raise ValueError("each request needs an ID and a prompt")
            if any(type(t) is not int or t < 0 for t in prompt):
                raise ValueError("invalid prompt token")
        training = model.training
        try:
            result = run_rollout(ctx, config, config.rollout_backend,
                                 [p for _, p in items], response_length, seed)
        finally:
            model.train(training)
        if result.sampler_logprobs is None:
            raise ValueError("missing original sampler logprobs")
        traces = []
        for (key, prompt), seq, lp in zip(items, result.seqs, result.sampler_logprobs, strict=True):
            tokens = tuple(seq.tolist())
            if tokens[:len(prompt)] != prompt or len(tokens) != len(prompt) + response_length:
                raise ValueError("rollout returned a different prompt or response length")
            if len(lp) != response_length:
                raise ValueError("incomplete sampler logprobs")
            traces.append(Trace(key, weight_version, tokens, tuple(lp.tolist())))
        return traces

    with install_kl0(model, config, kda_cache_dir=ctx.run_dir / f"kda{ctx.rank}"):
        active = True
        try:
            yield generate
        finally:
            active = False
