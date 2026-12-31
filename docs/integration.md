# Integrating KL0 with slime

The application owns the training loop, rewards, optimizer and version
assignments. Each rollout provider supplies original samples. The auditor
checks them against a separate training observation before the next update.

## Selecting a backend in slime

Choose the rollout framework once with `--kl0-backend`. The adapter derives
two independent properties from the current deployment.

| Property | Question | Megatron rollout | SGLang rollout |
| --- | --- | --- | --- |
| `Backend.architecture` | Do training and inference share a model implementation? | `homogeneous` (训推同构) | `heterogeneous` (训推异构) |
| `Backend.mode` | How many engines execute the policy? | `single` | `dual` |

`configure_kl0` records these values in `args.kl0_architecture` and
`args.kl0_engine_mode`. The same names appear in shared rollout sample metadata.
Scheduling is separate. A synchronous SGLang rollout still uses two engines,
even if they time-share the same GPUs. Asynchronous SGLang rollout may
produce samples from older weights. The shared Megatron adapter requires
synchronous execution. The audit policy only controls how to handle drift.

Register the KL0 flags in the application's slime driver. The upstream
launcher only recognizes them after the driver registers `add_kl0_arguments`.
Configure the backend before creating the rollout manager, which copies the
arguments into a separate process.

```python
from slime.utils.arguments import parse_args
from slime_kl0 import Backend
from slime_kl0.integrations.slime import add_kl0_arguments, configure_kl0

args = parse_args(add_custom_arguments=add_kl0_arguments)
args.kl0_trace_dir = trace_directory  # private shared directory for this job
backend = Backend(args.kl0_backend)
if backend is Backend.MEGATRON:
    args.kl0_actor_registry_name = job_name
    args.kl0_tokenizer_path = args.hf_checkpoint
    args.kl0_reward_fn_path = "my_project.rewards.score_sample"
create_models = configure_kl0(args)
```

The application supplies the directory, job name and serializable paths for the
tokenizer and reward function (`args.kl0_tokenizer_path` and
`args.kl0_reward_fn_path`). Passing string paths instead of live Python objects
keeps `args` equal across cross-process `deepcopy` checks in slime's
`slime/ray/serving.py` `validate_attachment`. In-process local doubles can still
set `args.kl0_tokenizer` and `args.kl0_reward_fn` directly.
Keep the driver's placement and manager setup. At the existing model creation
call, use `actor_model, critic_model = create_models(args, pgs, rollout_manager)`.
For `--kl0-backend megatron` this selects the shared actor subclass (requiring
`megatron-kl0[runtime]==0.2.0`). For `--kl0-backend sglang` it preserves
slime's training factory and attaches the capture and replay hooks without
requiring `megatron-kl0`. The adapter rejects conflicting custom hooks.
See the backend-specific requirements below.

In upstream slime (`d07f0eb1` and compatible images), `parse_args` requires
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
whenever `--get-mismatch-metrics` is enabled. Pass both flags and leave
`--use-tis` disabled. For datasets with chat-message prompts such as DAPO
(`list[dict]` messages), also pass `--apply-chat-template` or provide
pre-formatted plain-text prompts.

Use `--kl0-policy strict` or `--kl0-policy report` to override the backend
default on synchronous jobs. The offline `slime-kl0 audit` command accepts
the same two flags and their shorter forms `--backend` and `--policy`.

## Audit contract

Each line in [the Megatron example](../examples/megatron.jsonl) contains a
`backend` and two independently collected objects, `rollout` and `training`.
Use `megatron` or `sglang` for the backend. The CLI and SGLang rank summaries
include `architecture` and `mode`. Both fields are optional on input so older
JSONL files still work. If present, each must match the selected backend.
For example, an SGLang trace has `"architecture": "heterogeneous"` and
`"mode": "dual"` even when the two scores match exactly.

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

## Shared Megatron context

In the homogeneous architecture, the shared Megatron backend delegates model patching and generation to
`megatron-kl0[runtime]==0.2.0` through its top-level API
(`KL0Config`, `RuntimeContext`, `KL0Engine`, `RolloutRequest`,
`make_request_seed`, `reset_cpu_sync_group`). It reuses the actor's model and
existing Megatron process groups. Keep the patch context active across
generation, training replay and optimizer steps. Enter it once per actor,
without a second installation on the same model.

```python
from megatron_kl0 import KL0Config
from slime_kl0.backends.megatron import shared_megatron

with shared_megatron(ctx, KL0Config.from_env()) as generate:
    traces = generate(local_prompts, weight_version=version, response_length=16, seed=rank_seed)
    # Feed the generated sequences to slime for reward calculation and replay.
    # Compare independently captured training traces before the optimizer update.
```

Here `ctx` is an initialized `megatron_kl0.RuntimeContext`. If `megatron-kl0`
is missing or does not match `0.2.0`, opening the shared Megatron backend fails
explicitly with an `ImportError`.
`local_prompts` maps request IDs to prompt token IDs. All expert-parallel ranks
must enter the same collective calls with compatible batches. Coordinate input
validation and failures across ranks in the caller. The fixed-length adapter
requires TP=1, temperature 1 and unfiltered sampling. It restores model mode on
return.

`shared_megatron()` manages the shared instance for the `megatron` backend.
Within `megatron-kl0`, `ROLLOUT_BACKEND` selects `seq`, `batched_eager` or
`piecewise_graph`. `native_train` is a training-only benchmark without sampled
evidence.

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
samples to check global coverage. Enable `--get-mismatch-metrics` together with
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
(leaving `--use-tis` disabled) so slime computes independent actor scores before
the optimizer step. Every synchronous actor rank must enter the pre-update hook once with
complete responses. A missing or corrupt record on one rank blocks training
on its peers. Process loss still requires launcher timeouts and teardown.
Keep `Sample.rollout_id` for slime's per-execution loss grouping. The training
iteration is stored separately in `sample.metadata["kl0_rollout_id"]`.

## Shared Megatron with Ray

Use the [driver adapter](../src/slime_kl0/integrations/slime/entrypoint.py)
with slime's synchronous, actor-only training loop and `megatron-kl0[runtime]==0.2.0`.
Set `--rollout-num-gpus 0`, `--no-offload-train`, `--no-offload-rollout`,
`--get-mismatch-metrics` and
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
(without `--use-tis`). Use object-store transport and TP, PP and CP of one.
Leave evaluation, release-train and asynchronous rollout disabled.

Configure a unique `args.kl0_actor_registry_name` per job before calling
`create_rollout_manager(args, ...)`, set `args.kl0_tokenizer_path` for text
prompts (loaded inside the rollout process via
`slime.utils.processing_utils.load_tokenizer` or
`transformers.AutoTokenizer.from_pretrained`), and set
`args.kl0_reward_fn_path` to a module-level synchronous reward function
accepting `(args, sample)` (loaded via `slime.utils.misc.load_function`).
For chat-message datasets such as DAPO (`list[dict]` messages), pass
`--apply-chat-template` or convert prompts to plain text.

### MoE dispatcher flags, actor environment, and backend evidence

For `--kl0-backend megatron`, the default preset (`KL0_PRESET=default`) uses
regular DeepEP (`MOE_DISPATCHER=deepep`) and DeepGEMM BF16 expert
forward (`MOE_EXPERT_GEMM=deepgemm`, TE backward), while `KL0_PRESET=compat`
defaults to `alltoall` + `te`. Pass the pre-construction Megatron CLI flags
from `megatron_dispatcher_cli_args()` before building the model and pass
`megatron_actor_runtime_env()` to Ray actor runtime environments so all actors
share the exact `KL0_PRESET`, `MOE_DISPATCHER`, `MOE_EXPERT_GEMM`, and optional
`DG_JIT_CACHE_DIR` / `MEGATRON_KL0_DEEPGEMM_CACHE_MODE` settings.
`configure_kl0(args)` and `validate_shared_ray_args(args)` check that Megatron
dispatcher args match the requested `MOE_DISPATCHER` before model creation and
fail closed with actionable switches (`MOE_DISPATCHER=alltoall`,
`MOE_EXPERT_GEMM=te`, or `KL0_PRESET=compat`) if dependencies or build
capabilities are missing. Each shared actor reports active backend verification
and JIT cache info via `actor.get_kl0_state()["moe_backend"]`. These checks
apply only to homogeneous `--kl0-backend megatron` runs and do not alter
heterogeneous `--kl0-backend sglang` audits.

For shared jobs, prepare `megatron_actor_runtime_env()` before importing slime
or SGLang. If you specify `DG_JIT_CACHE_DIR`, the helper sets the same path
for `SGLANG_DG_CACHE_DIR` in the actor environment so imports preserve the
selected cache. It also forwards `MEGATRON_KL0_GRAPH_MOE_STATIC`,
`MEGATRON_KL0_DEEPGEMM_MASKED_EVAL` and
`MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS`. By default, eligible small
evaluation batches use masked GEMM and training uses contiguous GEMM.

The shared training factory binds the actor group and installs the
pre-update audit. Leave
`rollout_data_postprocess_path` unset for this built-in audit. Keep slime's
`update_weights()` calls. After training, this call advances the shared
version across the ranks and allows another rollout on the same model.
Call `close_kl0()` on each actor before shutdown. During driver cleanup,
call `unbind_shared_actors(job_name)` from `slime_kl0.integrations.slime.entrypoint`.

Fixed generation pads uneven ranks and removes dummy results. With
`args.kl0_continuous_batching = True`, set `args.kl0_slot_capacity` and
`args.kl0_eos_token_ids`. Idle ranks still participate in synchronization.
Discard the affected actor group after a collective failure.

## SGLang and Megatron

This heterogeneous architecture pairs a separate SGLang inference engine
with the Megatron trainer. Co-location changes GPU placement only.

Keep slime's existing serving, weight updates and rewards. Set
`--get-mismatch-metrics` and
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
(without `--use-tis`) for independent replay. The driver above registers
both hooks automatically. To wire them manually in an existing driver,
use the following slime options.

```text
--get-mismatch-metrics
--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function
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
`rollout-<id>/rank-<rank>.summary.json` (and `rollout-<id>/rank-<rank>.jsonl`
for same-version pairs) once per rank per rollout. To keep
`args.kl0_training_weight_version` automatically synced with slime's live
`weight_updater.weight_version` on every Megatron rank without altering training
or weight updates, wrap the training actor with
`create_dual_engine_audit_actor_cls()` (or `DualEngineAuditActorMixin`).
Missing evidence, masked responses, version skew and altered rollout data raise
errors. The default policy writes numerical differences for inspection. Set
`args.kl0_policy = "strict"` to raise after writing differences.
The driver must propagate worker failures to the entire group.

For asynchronous disaggregated rollouts
(`slime.rollout.fully_async_rollout.generate_rollout_fully_async`), pass
`--kl0-backend sglang --kl0-policy report --kl0-allow-stale-versions`.
In this report-only mode, sample evidence is indexed across rollout boundaries
(`by-index/sample-<idx>.json`). Same-version (`lag == 0`) and stale
(`0 < lag`, `rollout_ver < train_ver`) samples are accounted separately in
`rank-<rank>.summary.json` (`same_version_positions`, `same_version_bit_diffs`,
`same_version_max_abs` vs `stale_positions`, `stale_bit_diffs`, `stale_max_abs`,
plus `consumed_positions`, `weight_version_lags`, `max_weight_version_lag`,
`mean_weight_version_lag`, `kl0_covered`). Stale samples are never relabeled or
counted as KL0; when `same_version_positions == 0`, same-version diff/max_abs
fields are emitted as `null` (unavailable). Future versions and
`--kl0-policy strict` remain rejected.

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
failure propagation. The model and optimizer unit tests use doubles. A separate
four-H200 run exercised the synchronous slime Ray loop with a shared
four-layer GLM-5.3-Flash model and two GRPO updates. Live SGLang weight
synchronization and the [upstream GLM-5.2 tests](compatibility.md) require
their own evidence.

## Adding another provider

Keep service management and weight transfer outside the audit module.
For a future vLLM adapter, collect the chosen token's logprob at each step,
the original token IDs and the confirmed weight version. Test token alignment,
partial requests, missing data and stale versions before enabling the provider.
Require an actual two-round training run with a weight update before claiming
live integration. Selecting vLLM currently fails explicitly.
