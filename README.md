# KL0 for slime

KL0 adds an optional consistency check to [slime](https://github.com/THUDM/slime).
It compares each sampled token’s rollout log probability with the value
Megatron recomputes before the policy update. Both observations must cover
the same policy version, prompt and response. The audit counts differences
in the FP32 bit patterns, including the sign of zero.

You can audit an existing SGLang rollout or use a shared Megatron model
for both rollout and training. slime manages the training loop and rewards.

## Choose a rollout backend

Megatron handles training in both architectures. The rollout backend
determines the engine mode automatically.

| Backend | Engine mode | Rollout and training | Default audit policy |
| --- | --- | --- | --- |
| `megatron` | Single-engine | Share one Megatron model instance with no cross-engine weight transfer | `strict` |
| `sglang` | Dual-engine | Keep slime’s existing weight synchronization and compare SGLang samples with Megatron replay | `report` |
| `vllm` | Dual-engine | Planned vLLM adapter | Unavailable |

A [slime driver with KL0 enabled](docs/integration.md#selecting-a-backend-in-slime)
accepts `--kl0-backend megatron` or `--kl0-backend sglang`. Add
`--kl0-policy strict` to stop on drift or `--kl0-policy report` to record
it and continue. Both policies require complete, aligned evidence.
When enabling `--get-mismatch-metrics` with slime's `parse_args`, also pass
`--custom-tis-function-path slime.backends.megatron_utils.loss.vanilla_tis_function`
and leave `--use-tis` disabled.

The adapters have CPU integration tests with local Ray processes and synthetic
model outputs. GPU training through Ray and live SGLang synchronization still
need hardware validation.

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

## Exercise the shared model

The `megatron` rollout backend uses the optional `megatron-kl0[runtime]==0.2.0`
engine package alongside a compatible slime and Megatron-LM environment with
PyTorch, Triton, Transformer Engine, FLA, TileLang and the GLM-5.3-Flash model
plugin. Install `megatron-kl0[runtime]==0.2.0` from a local checkout or wheel
(it is not yet published to PyPI), then install `slime-kl0[megatron]` or pass
`MEGATRON_KL0_ROOT=/path/to/Megatron-KL0`. Supply the GPU stack separately.
Use four available H200 GPUs, a four-layer GLM-5.3-Flash checkpoint and a new
output directory.

```bash
python -m pip install -e /path/to/Megatron-KL0'[runtime]' -e .
SLIME_ROOT=/path/to/slime MEGATRON_ROOT=/path/to/Megatron-LM \
GPUS=0,1,2,3 HF_CHECKPOINT=/path/to/checkpoint \
PROMPT_DATA=/path/to/prompts.jsonl RUN_DIR=/path/to/new-run \
CASES=16:4 REPEATS=1 CHECK_KL0=1 STRICT_KL0=1 bash scripts/run_e2e.sh
```

Each input line should contain a `prompt` array with text in `prompt[0].content`.
The example generates 16 tokens for each of four requests. It checks rollout
and replay before and after an optimizer update. Inspect the generated
`piecewise_graph_summary.json` for the measured positions and differences.

## Development

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

[Apache-2.0](LICENSE)
