# Verifying slime compatibility

The reference revision is [THUDM/slime d07f0eb1](https://github.com/THUDM/slime/tree/d07f0eb18a951beb0c6883d52d00d19fae854685).
Pin the slime, Megatron, SGLang and kernel versions for each run. Keep the
original logs, weight synchronization acknowledgements and per-rank results.

## CPU contract checks

Use a trusted checkout of that revision and a CPU environment with PyTorch.
Run from this repository.

```bash
KL0_TEST_SLIME_ROOT=/path/to/slime PYTHONPATH=src \
  python -B -m unittest discover -s tests/upstream -v
```

These tests inspect the sample and hook interfaces. They run slime's actual
layer comparator on synthetic tensors, once with matching visible positions
and once with a change at layer 3. Without the checkout the external checks
are skipped. Neither case launches Ray or loads model weights.

With CPU PyTorch and Ray installed, run the process-level tests in a fresh
Python process on a development machine. This starts a local CPU Ray
instance and shuts it down after the test.

```bash
PYTHONPATH="$PWD/src" KL0_TEST_LOCAL_RAY=1 RAY_USAGE_STATS_ENABLED=0 \
  python -B -m unittest discover -s tests/integration -v
```

## GLM-5.2 with SGLang and Megatron

Use the [upstream reproducibility recipe](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/docs/zh/advanced/reproducibility.md)
and its patched Megatron environment. Reproduce both [the online test](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/tests/test_glm52_6layer_deterministic_e2e.py)
and [the layer test](https://github.com/THUDM/slime/blob/d07f0eb18a951beb0c6883d52d00d19fae854685/tests/test_glm52_layerwise_zero_e2e.py)
unchanged before adding hooks. Run these commands in the **slime checkout on
an isolated eight-GPU host**. The tests manage Ray processes and can stop
existing jobs. Record skipped tests separately.

```bash
python -m pytest -v -rs tests/test_glm52_6layer_deterministic_e2e.py
python -m pytest -v -rs tests/test_glm52_layerwise_zero_e2e.py
```

The first test uses the six-layer FP8 model, EP8 and one rollout after the
initial weight sync. Its default gate accepts a finite aggregate
`train_rollout_logprob_abs_diff` between zero and `9.999e-7`. Keep that gate.
The short test caps responses at 32 tokens and requires zero maximum absolute
difference at matched visible positions in layers 0 through 5. The terminal
token may have no training row. To inspect the comparator's JSON and locate
the earliest differing layer, run

```bash
slime-kl0 layerwise /path/to/comparator.json --layers 6
```

Run a separate instrumented trial with the [dual-engine hooks](integration.md#sglang-and-megatron).
Compare independently produced FP32 scores before each update. Include a
second rollout after a nonzero policy update and a confirmed sync for that
version. Preserve the original aggregate metric alongside bit differences.

## Reporting results

| Question | Evidence to retain |
| --- | --- |
| Does sampling repeat across independent runs? | Seeds, prompts, sampling parameters, ordered response IDs and stop reasons |
| Do sampled-token scores agree within one run? | Version, request and token identity, FP32 bit differences and positions checked |
| Do full distributions agree? | Full-vocabulary logits, mismatching rows and FP64 KL at audited positions |
| Where do the two forward paths first diverge? | Matched requests, positions, layer coverage and first layer with nonzero maximum absolute difference |
| Does training repeat across runs? | Initial state and per-rank, per-step gradients, updated parameters, Adam state and shard-to-parameter map |

A pass in one row gives no guarantee for another. Report the training and
inference frameworks, engine count, weight sharing and scheduling separately.
For example, the homogeneous Megatron adapter shares a model, while the
heterogeneous SGLang adapter synchronizes weights between engines. Compare
only same-version samples for KL0. If none are available, report coverage
as zero and the difference count as unavailable.

Match models, weights, precision, total GPU count, prompts and generation
budgets for performance comparisons. Include weight synchronization in wall
time and count response tokens consumed by training. For asynchronous runs,
report queue wait time and policy version lag separately.

## Migrating existing scripts and handling older `megatron-kl0==0.2.0` builds

- **Default MoE backend change**: Homogeneous `megatron` runs with
  `KL0_PRESET=default` now default to `MOE_DISPATCHER=deepep` (regular DeepEP
  through Megatron Flex) and `MOE_EXPERT_GEMM=deepgemm` (BF16 masked
  or contiguous forward, TE backward). Set
  `MOE_DISPATCHER=alltoall MOE_EXPERT_GEMM=te` to keep the previous MoE backends.
  For trajectory comparisons, also match the remaining settings, weights,
  inputs and seeds. The `compat` preset changes other settings too.
- **Same-version capability checks**: `load_megatron_kl0()` inspects runtime
  capability exports (`VALID_MOE_DISPATCHERS`, `VALID_MOE_EXPERT_GEMMS`,
  `DEFAULT_MOE_DISPATCHER`, `DEFAULT_MOE_EXPERT_GEMM`) in addition to the
  `0.2.0` version string. If an older `megatron-kl0==0.2.0` build lacks DeepEP /
  DeepGEMM support or uses legacy defaults, `Slime-KL0` fails closed with
  instructions to upgrade `megatron-kl0` or explicitly set
  `MOE_DISPATCHER=alltoall MOE_EXPERT_GEMM=te` (or `KL0_PRESET=compat`).
- **Sampling trajectories vs same-version KL0**: Switching `MOE_DISPATCHER`
  between `alltoall` and `deepep` changes collective reduction order and can
  change sampled token sequences across runs, while preserving 0 FP32 bit diffs
  between rollout and training replay within each run.
- **DeepGEMM JIT cache**: Reuse a writable `DG_JIT_CACHE_DIR` across compatible
  runs to avoid recompilation overhead, or set
  `MEGATRON_KL0_DEEPGEMM_CACHE_MODE=isolated` for clean cold-start audits.
