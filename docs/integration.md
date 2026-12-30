# Integrating KL0 with slime

The application owns the training loop, rewards, optimizer and version
assignments. Each rollout provider supplies original samples. The auditor
checks them against a separate training observation before the next update.

## Audit contract

Each line in [the shared example](../examples/shared.jsonl) contains a
`backend` and two independently collected objects, `rollout` and `training`.

| Field on each object | Meaning |
| --- | --- |
| `request_id` | A nonempty string unique within the weight version. Include rank and sample index where necessary. |
| `weight_version` | A nonempty string identifying the weights actually used by that producer. |
| `tokens` | All token IDs, including the nonempty prompt, in generation order. Remove padding first. |
| `logprobs` | Finite log probabilities for the nonempty response suffix only, one per token. |

Use matching logprob definitions, normalization, temperature and sampling
settings. Compare training values before updating the policy. A version label
alone cannot prove that remote weights have synchronized. Retain the engine
acknowledgement and its reported version. Never substitute a trainer score for
a missing rollout score.

The audit rejects mismatched versions, request IDs, token IDs or response
lengths. `bit_diffs` counts unequal FP32 values. `first_diff` in the CLI
identifies the one-based line and zero-based response index. A match covers
the supplied sampled positions only. Full-vocabulary KL, gradient reproducibility
and audit completeness across workers need separate checks.

## Shared Megatron

The shared engine is part of `slime_kl0.megatron`. It uses the actor's model
and the existing Megatron process groups. Only the standalone entry points
initialize their own distributed runtime. Keep the patch context active across
generation, training replay and optimizer steps. Enter it once per actor,
without a second installation on the same model.

```python
from slime_kl0.backends.shared import shared_megatron
from slime_kl0.megatron import KL0Config

with shared_megatron(ctx, KL0Config.from_env()) as generate:
    traces = generate(local_prompts, weight_version=version, response_length=16, seed=rank_seed)
    # Feed the generated sequences to slime for reward calculation and replay.
    # Compare independently captured training traces before the optimizer update.
```

Here `ctx` is an initialized `slime_kl0.megatron.integrations.megatron.RuntimeContext`.
`local_prompts` maps request IDs to prompt token IDs. All expert-parallel ranks
must enter the same collective calls with compatible batches. Coordinate input
validation and failures across ranks in the caller. The fixed-length adapter
requires TP=1, temperature 1 and unfiltered sampling. It restores model mode on
return. The standalone benchmark also supports continuous batching.

`shared_megatron` identifies the rollout provider. Within the provider,
`ROLLOUT_BACKEND` selects `seq`, `batched_eager` or `piecewise_graph`.
`native_train` is a training-only benchmark without sampled evidence.

## SGLang and Megatron

Keep the existing slime deployment, including its SGLang workers and weight
updates. The [slime Sample adapter](../src/slime_kl0/integrations/slime.py)
reads `tokens`, `response_length`, `rollout_log_probs` and `weight_versions`.
It rejects masked responses and mixed versions. A sample without a reported
version cannot pass this audit. For a completed, non-streaming SGLang response
with log probabilities enabled, an alternative is

```python
from slime_kl0.backends.sglang import from_response

rollout = from_response(response, request_id=request_id, prompt_tokens=prompt_token_ids)
```

The adapter reads `meta_info.output_token_logprobs` and
`meta_info.weight_version`. See the upstream [sample fields](https://github.com/THUDM/slime/blob/main/slime/utils/types.py)
and [SGLang rollout](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py).
Check your installed version before using these adapters.

## Adding another provider

Keep service management and weight transfer outside the audit module.
For a future vLLM adapter, collect the chosen token's logprob at each step,
the original token IDs and the confirmed weight version. Test token alignment,
partial requests, missing data and stale versions before enabling the provider.
Require an actual two-round training run with a weight update before claiming
live integration. Selecting vLLM currently fails explicitly.
