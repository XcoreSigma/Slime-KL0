# KL0 for slime

**Bit-exact training–inference consistency for [slime](https://github.com/THUDM/slime)**

Slime-KL0 checks whether Megatron reproduces the rollout engine’s log
probability for every sampled token. Before each policy update, it compares
the FP32 bits of both scores for the same policy version, prompt and response.
slime keeps control of rewards and training.

## Choose a rollout backend

Megatron trains the policy in both architectures. Choose `megatron` to share
the training model during rollout, or `sglang` to audit an existing serving
engine while keeping slime’s weight synchronization.

| Training and inference | Rollout backend | Current deployment | Default audit |
| --- | --- | --- | --- |
| Homogeneous (训推同构) | `megatron` | One shared Megatron instance, no weight transfer | `strict` |
| Heterogeneous (训推异构) | `sglang` | Separate Megatron and SGLang engines | `report` |
| Heterogeneous (planned) | `vllm` | Separate Megatron and vLLM engines | Unavailable |

Architecture describes which model implementations run training and inference.
Engine mode describes how many engines run them. For example, two Megatron
replicas could be homogeneous while using two engines. The current Megatron
adapter shares one instance. Both architectures need measurements to establish
bit-exact agreement.

A [slime driver with KL0 enabled](docs/integration.md#selecting-a-backend-in-slime)
accepts `--kl0-backend megatron` or `--kl0-backend sglang`. Add
`--kl0-policy strict` to stop on drift or `--kl0-policy report` to record
it and continue. Both policies require complete, aligned evidence.
When enabling `--get-mismatch-metrics` with slime's `parse_args`, also pass
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
and leave `--use-tis` disabled.

In a synchronous slime Ray run on four H200 GPUs, a four-layer GLM-5.3-Flash
model matched at all 128 sampled positions across two GRPO updates. For
[asynchronous SGLang audits](docs/integration.md#sglang-and-megatron),
the report separates stale samples from same-version comparisons.

## Try a CPU audit

The base package, SGLang audit hooks and offline CLI need Python 3.10 or later
and no third-party packages (and do not require `megatron-kl0`).
From the repository root in an activated Python environment, run

```bash
python -m pip install -e .
slime-kl0 audit --backend megatron examples/megatron.jsonl
slime-kl0 audit --backend sglang examples/sglang.jsonl
```

Both examples are synthetic. The Megatron example matches at all three positions.
The SGLang example deliberately differs at one of two positions by 0.125.
Select `--policy strict` to exit with code 1 on any difference or
`--policy report` to report differences and continue. Both policies reject
incomplete or incomparable records with exit code 2. The table shows the
defaults. The shorter `--strict` option also selects strict mode.

## Audit an existing slime rollout

Capture the original sample and collect the training-side tokens, version
and log probabilities from Megatron before the optimizer step.

```python
from slime_kl0 import Trace, compare
from slime_kl0.integrations.slime import from_sample

rollout = from_sample(sample, request_id=request_id)
training = Trace(replay_id, replay_version, tuple(replay_tokens), tuple(replay_logprobs))
result = compare(rollout, training)
print(result.bit_diffs, result.positions, result.max_abs)
```

See [trace requirements and integration examples](docs/integration.md)
for versioning, engine lifecycle and token alignment. The
[slime compatibility guide](docs/compatibility.md) explains how to retain
upstream checks and use `slime-kl0 layerwise` to locate a mismatch.

## Try unified training and inference with Megatron

The `megatron` rollout backend uses the optional [Megatron-KL0](https://github.com/XcoreSigma/Megatron-KL0)
package (`megatron-kl0[runtime]==0.2.0`) alongside a compatible slime and Megatron-LM environment with
PyTorch, Triton, Transformer Engine, FLA, TileLang and the GLM-5.3-Flash model
plugin. Install `megatron-kl0[runtime]==0.2.0` from a local checkout or wheel
(it is not yet published to PyPI), then install `slime-kl0[megatron]` or pass
`MEGATRON_KL0_ROOT=/path/to/Megatron-KL0`. Supply the GPU stack separately.
Use four available H200 GPUs, a four-layer GLM-5.3-Flash checkpoint and a new
output directory.

```bash
python -m pip install -e '/path/to/Megatron-KL0[runtime]' -e '.[megatron]'
SLIME_ROOT=/path/to/slime MEGATRON_ROOT=/path/to/Megatron-LM \
GPUS=0,1,2,3 HF_CHECKPOINT=/path/to/checkpoint \
PROMPT_DATA=/path/to/prompts.jsonl RUN_DIR=/path/to/new-run \
CASES=16:4 REPEATS=1 CHECK_KL0=1 STRICT_KL0=1 bash scripts/run_e2e.sh
```

Each input line should contain a `prompt` array with text in `prompt[0].content`.
The example generates 16 tokens for each of four requests. It checks rollout
and replay before and after an optimizer update. Inspect the generated
`piecewise_graph_summary.json` for the measured positions and differences.

For a shared Megatron model, the default high-performance preset
(`KL0_PRESET=default`) enables regular DeepEP (`MOE_DISPATCHER=deepep`) and
DeepGEMM BF16 expert forward (`MOE_EXPERT_GEMM=deepgemm`). Eligible small
decode batches use masked GEMM. Training uses contiguous GEMM for the
forward pass and Transformer Engine for the backward pass.
`KL0_PRESET=compat` and `ROLLOUT_BACKEND=native_train` default to
`MOE_DISPATCHER=alltoall` and `MOE_EXPERT_GEMM=te`. Both switches can be
overridden independently, and missing dependencies or incompatible `0.2.0`
builds stop setup with instructions for resolving the conflict.

When launching a slime Ray driver directly with `--kl0-backend megatron`, pass
the pre-construction flags from `megatron_dispatcher_cli_args()` (defaulting to
`--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep`)
and propagate `megatron_actor_runtime_env()` (which forwards
`MEGATRON_KL0_CACHE_MODE`, `MEGATRON_KL0_CACHE_ROOT`,
`MEGATRON_KL0_LEADER_PRECOMPILE`, subsystem cache directories including
`DG_JIT_CACHE_DIR` / `SGLANG_DG_CACHE_DIR`, and decode flags such as
`MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP` and `MEGATRON_KL0_GRAPH_DSA_MLA`) to the
training actors. `SharedMegatronActor.init()` binds reusable fingerprinted
caches before model initialization and exposes `kl0_cache` and
`precompile_stats` via `get_kl0_state()`. Heterogeneous `--kl0-backend sglang`
audits are unaffected. Keep the dispatcher fixed to reproduce a previous
sampling trajectory.

## Development

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

[Apache-2.0](LICENSE)
