#!/bin/bash
# Single-framework Megatron strict KL0 rollout + training launcher (GLM-5.3-Flash).
# Requires megatron-kl0[runtime]==0.2.0, Megatron-LM, slime, FLA, and TileLang.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "${MODEL_ARGS_FILE:-$REPO_ROOT/scripts/model_args_4l.sh}"

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the HF weights directory}"
: "${PROMPT_DATA:?Set PROMPT_DATA to the prompt jsonl path}"
: "${RUN_DIR:?Set RUN_DIR to a brand-new output directory}"
: "${GPUS:?Set GPUS to four checked GPU indices, e.g. 4,5,6,7}"

if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse existing RUN_DIR: $RUN_DIR" >&2
  exit 1
fi
mkdir -p "$RUN_DIR"

export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONPATH="$REPO_ROOT/src:${MEGATRON_KL0_ROOT:+$MEGATRON_KL0_ROOT/src:}${SLIME_ROOT:-/root/slime}:${MEGATRON_ROOT:-/root/Megatron-LM}:${PYTHONPATH:-}"

python3 -B -c "from slime_kl0.backends.megatron import load_megatron_kl0; load_megatron_kl0()"

# Deterministic CUDA / NCCL environment
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ALGO=Ring NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
export NCCL_CUMEM_ENABLE=0
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

# Recommended single-framework KL0 configuration
export DSA_BACKEND=${DSA_BACKEND:-persistent}
export CAUSAL_DIAG=${CAUSAL_DIAG:-1}
export STABLE_IX=${STABLE_IX:-1}
export TILED=${TILED:-1}
export MHC_TILES=${MHC_TILES:-1}
export ROUTER_TILES=${ROUTER_TILES:-1}
export NO_BF16_RED=${NO_BF16_RED:-1}
export TRAIN_PAD=${TRAIN_PAD:-floor}
export MOE_PAD=${MOE_PAD:-active}
export EXPERT_ROWS=${EXPERT_ROWS:-2048}
export RESP_ONLY_LP=${RESP_ONLY_LP:-1}
export LP_CHUNK=${LP_CHUNK:-1}
export TILE=${TILE:-128}
export FAST=${FAST:-1}
export REUSE_BOUNDS=${REUSE_BOUNDS:-1}
export STEPS=${STEPS:-4}
export N=${N:-16}
export AUDIT=${AUDIT:-1}

torchrun \
  --master-addr=127.0.0.1 \
  --master-port="${PORT:-39721}" \
  --nproc-per-node="${NPROC:-4}" \
  -m megatron_kl0.training.trainer "${MODEL_ARGS[@]}" \
  --debug-train-only --actor-num-nodes 1 --actor-num-gpus-per-node "${NPROC:-4}" \
  --hf-checkpoint "$HF_CHECKPOINT" --megatron-to-hf-mode raw --seed 42 \
  --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label \
  --rollout-seed 42 --num-rollout "$STEPS" --rollout-batch-size 1 --n-samples-per-prompt "${NPROC:-4}" \
  --num-steps-per-rollout 1 --global-batch-size "${NPROC:-4}" --micro-batch-size 1 \
  --pg-loss-type reinforce --advantage-estimator grpo --calculate-per-token-loss \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size "${NPROC:-4}" --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length 8192 --max-position-embeddings 8192 --log-probs-chunk-size "$LP_CHUNK" \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --no-load-optim --no-load-rng --freeze-params-name-list 'model.visual.*' \
  --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --deterministic-mode --distributed-timeout-minutes 8
