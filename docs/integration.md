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

## Shared Megatron in slime's standard Ray loop

For slime's standard Ray training loop (`slime/train.py`,
`slime/ray/placement_group.py`, `slime/ray/rollout.py`,
`slime/backends/megatron_utils/actor.py`), use the integration package under
[slime_kl0.integrations.slime](../src/slime_kl0/integrations/slime/__init__.py):

1. **Actor lifecycle (`create_shared_megatron_actor_cls` / `SharedMegatronActorMixin`)**:
   Pass the generated subclass to `create_training_models(..., actor_cls=...)`.
   On `init()`, each actor wraps its existing `self.model[0]` in a version-bound
   `SharedMegatronSession` and installs KL0 patches once.
   - `generate_shared_rollout(...)` always runs collective pre-flight across EP
     ranks before entering GPU collectives, comparing `[ok, version, response_length,
     step_shape, backend, mode]` (`step_shape` is the actual padded local batch
     size for fixed rollout or `slot_capacity` for continuous rollout).
   - Bound sessions reject arbitrary `weight_version` overrides. After
     `train_actor()` completes an in-place optimizer update, the actor blocks
     subsequent generation until `update_weights()` advances the bound version
     across all ranks in lockstep (keeping the same `self.model[0]` instance).
   - `sleep()` and `wake_up()` drop cached Gloo sync handles via
     `reset_cpu_sync_group(destroy=False)` so `offload_train` process-group
     reloads do not retain stale `WORLD` references.
   - `close_kl0()` idempotently uninstalls KL0 patches.
2. **Rollout hook (`make_shared_rollout_fn`)**:
   Matches slime's `--rollout-function-path` (`generate_rollout(args, rollout_id,
   data_source, evaluation=False)`). Uses `plan_fixed_ep_shards` (padding uneven
   or zero-prompt EP ranks with an explicit dummy prompt and stripping dummy
   outputs before returning traces) or `plan_continuous_ep_shards` (idle ranks
   participate with empty queues in `rollout_continuous`). Backfills each slime
   `Sample` via `apply_trace_to_sample` with `tokens`, `response_length`,
   `rollout_log_probs`, `weight_versions`, `rollout_id`, `status`, and metadata.
   On any rank failure or version skew, `RayActorCoordinator` fails fast and
   taints the actors so collectives cannot silently desynchronize.
3. **Pre-update audit hook (`make_shared_rollout_postprocess_hook`)**:
   Composes with slime's `--rollout-data-postprocess-path` inside
   `MegatronTrainRayActor.train_actor` after `compute_log_prob` and before
   `train(...)` updates weights. Compares original `rollout_log_probs` against
   pre-update trainer `log_probs` via `slime_kl0.audit.compare`, failing closed
   if the expected policy version is absent or if strict mode detects any
   `bit_diffs > 0`.

## SGLang and Megatron (dual-engine audit-only)

Keep the existing slime deployment, including its SGLang workers and weight
updates. The [slime Sample adapter](../src/slime_kl0/integrations/slime/samples.py)
reads `tokens`, `response_length`, `rollout_log_probs` and `weight_versions`.
It rejects masked responses and mixed versions. A sample without a reported
version cannot pass this audit. For a completed, non-streaming SGLang response
with log probabilities enabled, an alternative is

```python
from slime_kl0.backends.sglang import from_response

rollout = from_response(response, request_id=request_id, prompt_tokens=prompt_token_ids)
```

For live audit-only monitoring inside slime's standard dual-engine loop without
altering rollout or training behavior, attach
[DualEngineAuditRecorder](../src/slime_kl0/integrations/slime/dual_engine.py)
to slime's existing hooks:

- `--rollout-sample-hook-path`: `make_rollout_sample_hook(recorder)` snapshots
  original `Sample` rollout fields before reward computation or replay.
- `--rollout-data-postprocess-path`: `make_rollout_data_postprocess_hook(recorder,
  strict=False)` compares pre-update trainer `log_probs` against the captured
  rollout snapshot using an explicit `training_weight_version` (never inheriting
  the rollout's own version label), records bit differences, version mismatches,
  and in-transit mutations of `rollout_log_probs`, and can export JSONL pairs
  for `slime-kl0 audit --backend sglang`.

The adapter reads `meta_info.output_token_logprobs` and
`meta_info.weight_version`. See the upstream [sample fields](https://github.com/THUDM/slime/blob/main/slime/utils/types.py)
and [SGLang rollout](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py).
Check your installed version before using these adapters.

## Current verification boundary (CPU only; real GPU untested)

The slime/Ray integration adapters in `src/slime_kl0/integrations/slime/` and
`src/slime_kl0/backends/shared.py` have been verified **only on CPU** using
local unit and integration test doubles in `tests/integration/`. They have
**not** yet been verified on a real GPU cluster. Specifically, the following
remain untested on real hardware and must pass live GPU runs before claiming
end-to-end production readiness:

1. Live Ray cluster placement (`create_rollout_manager` / `create_training_models`)
   with multi-rank `MegatronTrainRayActor` actors and real NCCL/Gloo EP4/EP8
   collectives.
2. Shared-instance Megatron rollout + `train_actor` + `update_weights` across
   two real optimizer steps with real GLM-5.3-Flash / GLM-5.2 weights, verifying
   `PiecewiseGraphDecoder` reuse after `MegatronTrainRayActor` updates and
   bit-exact pre-update trainer logprob parity.
3. Real `offload_train` (`torch_memory_saver` `sleep()`/`wake_up()` and
   `reloadable_process_group` `WORLD` destroy/reload) interaction with installed
   KL0 patches and cached Gloo CPU sync groups.
4. Live dual-engine SGLang + Megatron slime runs verifying `--rollout-sample-hook-path`
   and `--rollout-data-postprocess-path` under real SGLang weight sync and
   `BatchBuilder` transport (`object-store` / `straw`).

## Adding another provider

Keep service management and weight transfer outside the audit module.
For a future vLLM adapter, collect the chosen token's logprob at each step,
the original token IDs and the confirmed weight version. Test token alignment,
partial requests, missing data and stale versions before enabling the provider.
Require an actual two-round training run with a weight update before claiming
live integration. Selecting vLLM currently fails explicitly.
