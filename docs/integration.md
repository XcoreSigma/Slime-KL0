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

## Shared Megatron (standalone context)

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
return.

`shared_megatron` identifies the rollout provider. Within the provider,
`ROLLOUT_BACKEND` selects `seq`, `batched_eager` or `piecewise_graph`.
`native_train` is a training-only benchmark without sampled evidence.

## Passing evidence between processes

slime's [BatchBuilder](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/slime/data/batch_builder.py#L463-L485)
forwards sample indices and can reorder rows across data-parallel ranks.
The standard split omits the original weight versions. Give the rollout
manager and all trainers the same fresh, job-specific `args.kl0_trace_dir`.
Use a private filesystem with hard-link support. These files contain prompt
and response tokens. Restrict access and remove them according to the job's
data retention policy.

The [evidence adapter](../src/slime_kl0/integrations/slime/evidence.py)
publishes one record per rollout and sample index. Training workers join on
those keys and verify full token sequences, response lengths and original
FP32 scores before comparing replay. Duplicate publication fails. Use complete
responses with all-one loss masks. Keep a manifest of all expected ranks and
samples to check global coverage. Enable `--get-mismatch-metrics` so slime
computes independent actor scores before the optimizer step. Every synchronous actor rank must enter the pre-update hook once with
complete responses. A missing or corrupt record on one rank blocks training
on its peers. Process loss still requires launcher timeouts and teardown.
Keep `Sample.rollout_id` for slime's per-execution loss grouping. The training
iteration is stored separately in `sample.metadata["kl0_rollout_id"]`.

## Shared Megatron with Ray

Use the [driver adapter](../src/slime_kl0/integrations/slime/entrypoint.py)
with slime's synchronous, actor-only training loop. Set
`--rollout-num-gpus 0`, `--no-offload-train`, `--no-offload-rollout` and
`--get-mismatch-metrics`. Use object-store transport and TP, PP and CP of one.
Leave evaluation, release-train and asynchronous rollout disabled.

Configure the driver **before** slime copies the arguments into
`create_rollout_manager`. Provide a unique registry name per job, a shared
trace directory, a tokenizer for text prompts and a synchronous reward
function that accepts `(args, sample)`. The following is a driver excerpt.
The application supplies the variables on the right.

```python
from slime_kl0.integrations.slime.entrypoint import (
    SHARED_ROLLOUT_FUNCTION_PATH, create_shared_training_models,
    unbind_shared_actors, validate_shared_ray_args,
)

args.kl0_actor_registry_name = job_name
args.kl0_trace_dir = trace_directory
args.kl0_tokenizer = tokenizer
args.kl0_reward_fn = reward_fn
args.rollout_function_path = SHARED_ROLLOUT_FUNCTION_PATH
validate_shared_ray_args(args, require_rollout_function_path=True)
```

In the driver, use `create_shared_training_models(args, pgs, rollout_manager)`
at the existing `create_training_models` call. The wrapper creates the actor
subclass, binds the actor group and installs the pre-update audit. Leave
`rollout_data_postprocess_path` unset for this built-in audit. Keep slime's
`update_weights()` calls. After training, this call advances the shared
version across the ranks and allows another rollout on the same model.
Call `close_kl0()` on each actor before shutdown and
`unbind_shared_actors(job_name)` from the driver during cleanup.

Fixed generation pads uneven ranks and removes dummy results. With
`args.kl0_continuous_batching = True`, set `args.kl0_slot_capacity` and
`args.kl0_eos_token_ids`. Idle ranks still participate in synchronization.
Discard the affected actor group after a collective failure.

## SGLang and Megatron

Keep slime's existing serving, weight updates and rewards. Use these
module-level hooks for separate rollout and training processes.

```text
--get-mismatch-metrics
--rollout-sample-hook-path slime_kl0.integrations.slime.dual_engine.capture_sample
--rollout-data-postprocess-path slime_kl0.integrations.slime.dual_engine.audit_batch
```

Set `args.kl0_trace_dir` before launching workers. In each trainer, set
`args.rank` to the global rank and `args.kl0_training_weight_version` to
the trainer's actual current policy version before each replay. Derive it
independently from the trainer's update state. Refresh it after every update.
These are application attributes, not additional slime CLI flags. Require
the rollout engine to report the synchronized version in its response.

The [hooks](../src/slime_kl0/integrations/slime/dual_engine.py) publish
`rollout-<id>/rank-<rank>.jsonl` once per rank per rollout. Missing evidence,
masked responses, version skew and altered rollout data raise errors.
The default policy writes numerical differences for inspection. Set
`args.kl0_audit_policy = "strict"` to raise after writing differences.
The driver must propagate worker failures to the entire group.

```bash
slime-kl0 audit --backend sglang --policy strict /path/to/rollout-0/rank-0.jsonl
```

For in-process experiments, the recorder and hook factories can share one
`DualEngineAuditRecorder`. For completed non-streaming HTTP responses,
`slime_kl0.backends.sglang.from_response` reads
`meta_info.output_token_logprobs` and `meta_info.weight_version`.

## Verification

The optional local Ray test passes synthetic samples between real processes
and checks reordered replay on two actors. A two-process Gloo test checks
failure propagation. The model and optimizer tests use doubles. Hardware validation of the standalone
engine is separate from multi-rank Ray training, live SGLang synchronization
and the [upstream GLM-5.2 tests](compatibility.md).

## Adding another provider

Keep service management and weight transfer outside the audit module.
For a future vLLM adapter, collect the chosen token's logprob at each step,
the original token IDs and the confirmed weight version. Test token alignment,
partial requests, missing data and stale versions before enabling the provider.
Require an actual two-round training run with a weight update before claiming
live integration. Selecting vLLM currently fails explicitly.
