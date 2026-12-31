#!/bin/bash
# Unified Megatron rollout and training launcher (GLM-5.3-Flash).
# Requires megatron-kl0[runtime]==0.2.0, Megatron-LM, slime, FLA, and TileLang.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "${MODEL_ARGS_FILE:-$REPO_ROOT/scripts/model_args_glm53.sh}"

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the HF weights directory}"
: "${PROMPT_DATA:?Set PROMPT_DATA to the prompt jsonl path}"
: "${RUN_DIR:?Set RUN_DIR to a brand-new output directory}"
: "${GPUS:?Set GPUS to checked GPU indices, e.g. 0,1,2,3 or 0,1,2,3,4,5,6,7}"

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
NPROC=${NPROC:-4}
WORLD_SIZE=$((NNODES * NPROC))
EP_SIZE=${EP_SIZE:-$WORLD_SIZE}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$WORLD_SIZE}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-$WORLD_SIZE}

if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse existing RUN_DIR: $RUN_DIR" >&2
  exit 1
fi
mkdir -p "$RUN_DIR"

export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONPATH="$REPO_ROOT/src:${MEGATRON_KL0_ROOT:+$MEGATRON_KL0_ROOT/src:}${SLIME_ROOT:-/root/slime}:${MEGATRON_ROOT:-/root/Megatron-LM}:${PYTHONPATH:-}"

# Deterministic CUDA / NCCL environment
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ALGO=${NCCL_ALGO:-Ring}
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
if [[ "$NNODES" -gt 1 ]]; then
  export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
  if [[ -n "${NCCL_SOCKET_IFNAME:-}" ]]; then export NCCL_SOCKET_IFNAME; fi
  if [[ -n "${GLOO_SOCKET_IFNAME:-}" ]]; then export GLOO_SOCKET_IFNAME; fi
else
  export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
  export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
  export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
fi
export NCCL_CUMEM_ENABLE=0
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

# Shared Megatron model settings
export KL0_PRESET=${KL0_PRESET:-default}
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

KL0_PRESET_NORM=$(printf '%s' "$KL0_PRESET" | tr '[:upper:]' '[:lower:]')
case "$KL0_PRESET_NORM" in
  default)
    DEFAULT_MOE_DISPATCHER=deepep
    DEFAULT_MOE_EXPERT_GEMM=deepgemm
    ;;
  compat)
    DEFAULT_MOE_DISPATCHER=alltoall
    DEFAULT_MOE_EXPERT_GEMM=te
    ;;
  *)
    echo "Unsupported KL0_PRESET: $KL0_PRESET (expected default or compat)" >&2
    exit 1
    ;;
esac
export KL0_PRESET="$KL0_PRESET_NORM"

MOE_DISPATCHER_NORM=$(printf '%s' "${MOE_DISPATCHER:-$DEFAULT_MOE_DISPATCHER}" | tr '[:upper:]' '[:lower:]')
MOE_EXPERT_GEMM_NORM=$(printf '%s' "${MOE_EXPERT_GEMM:-$DEFAULT_MOE_EXPERT_GEMM}" | tr '[:upper:]' '[:lower:]')
case "$MOE_DISPATCHER_NORM" in
  alltoall)
    MOE_DISPATCHER_ARGS=(--moe-token-dispatcher-type alltoall)
    ;;
  deepep)
    MOE_DISPATCHER_ARGS=(--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep)
    ;;
  *)
    echo "Unsupported MOE_DISPATCHER: ${MOE_DISPATCHER:-$DEFAULT_MOE_DISPATCHER} (expected alltoall or deepep)" >&2
    exit 1
    ;;
esac
case "$MOE_EXPERT_GEMM_NORM" in
  te|deepgemm) ;;
  *)
    echo "Unsupported MOE_EXPERT_GEMM: ${MOE_EXPERT_GEMM:-$DEFAULT_MOE_EXPERT_GEMM} (expected te or deepgemm)" >&2
    exit 1
    ;;
esac
export MOE_DISPATCHER="$MOE_DISPATCHER_NORM"
export MOE_EXPERT_GEMM="$MOE_EXPERT_GEMM_NORM"
if [[ -n "${DG_JIT_CACHE_DIR:-}" ]]; then
  export DG_JIT_CACHE_DIR
  export SGLANG_DG_CACHE_DIR="${SGLANG_DG_CACHE_DIR:-$DG_JIT_CACHE_DIR}"
fi
if [[ -n "${MEGATRON_KL0_DEEPGEMM_CACHE_MODE:-}" ]]; then export MEGATRON_KL0_DEEPGEMM_CACHE_MODE; fi

python3 -B -c "from slime_kl0.backends.megatron import load_megatron_kl0; load_megatron_kl0()"

torchrun \
  --nnodes="$NNODES" \
  --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" \
  --master-port="${PORT:-39721}" \
  --nproc-per-node="$NPROC" \
  -m megatron_kl0.training.trainer "${MODEL_ARGS[@]}" \
  --debug-train-only --actor-num-nodes "$NNODES" --actor-num-gpus-per-node "$NPROC" \
  --hf-checkpoint "$HF_CHECKPOINT" --megatron-to-hf-mode raw --seed 42 \
  --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label \
  --rollout-seed 42 --num-rollout "$STEPS" --rollout-batch-size 1 --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT" \
  --num-steps-per-rollout 1 --global-batch-size "$GLOBAL_BATCH_SIZE" --micro-batch-size 1 \
  --pg-loss-type reinforce --advantage-estimator grpo --calculate-per-token-loss \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size "$EP_SIZE" --expert-tensor-parallel-size 1 "${MOE_DISPATCHER_ARGS[@]}" \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --seq-length 8192 --max-position-embeddings 8192 --log-probs-chunk-size "$LP_CHUNK" \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --no-load-optim --no-load-rng --freeze-params-name-list 'model.visual.*' \
  --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --deterministic-mode --distributed-timeout-minutes 15
