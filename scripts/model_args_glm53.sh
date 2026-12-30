#!/bin/bash
# Parameterized GLM-5.3-Flash Megatron model arguments (4L, 8L, 12L, 16L, 45L).
# Default: NUM_LAYERS=4, DENSE_LAYERS=3 -> moe_layer_freq='[0]*3+[1]*1'.
NUM_LAYERS="${NUM_LAYERS:-4}"
DENSE_LAYERS="${DENSE_LAYERS:-3}"
if [[ ! "$NUM_LAYERS" =~ ^[0-9]+$ || ! "$DENSE_LAYERS" =~ ^[0-9]+$ || "$NUM_LAYERS" -lt "$DENSE_LAYERS" ]]; then
  echo "Invalid GLM-5.3-Flash layer counts: NUM_LAYERS=${NUM_LAYERS}, DENSE_LAYERS=${DENSE_LAYERS}" >&2
  return 1 2>/dev/null || exit 1
fi
MOE_LAYERS=$((NUM_LAYERS - DENSE_LAYERS))
if [[ "$MOE_LAYERS" -eq 0 ]]; then
  MOE_LAYER_FREQ="[0]*${DENSE_LAYERS}"
else
  MOE_LAYER_FREQ="[0]*${DENSE_LAYERS}+[1]*${MOE_LAYERS}"
fi

MODEL_ARGS=(
   --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider
   --model-name glm5_next
   --num-layers "$NUM_LAYERS"
   --hidden-size 4096
   --ffn-hidden-size 12288
   --num-attention-heads 64
   --num-query-groups 64
   --kv-channels 256
   --q-lora-rank 1536
   --kv-lora-rank 512
   --vocab-size 154880
   --make-vocab-size-divisible-by 64
   --disable-bias-linear
   --swiglu
   --untie-embeddings-and-output-weights
   --position-embedding-type none
   --normalization RMSNorm
   --norm-epsilon 1e-5
   --rotary-base 800000
   --num-experts 288
   --moe-layer-freq "$MOE_LAYER_FREQ"
   --moe-ffn-hidden-size 2048
   --moe-shared-expert-intermediate-size 2048
   --moe-router-topk 8
   --moe-router-score-function sigmoid
   --moe-router-pre-softmax
   --moe-router-enable-expert-bias
   --moe-router-bias-update-rate 0
   --moe-router-load-balancing-type seq_aux_loss
   --moe-router-topk-scaling-factor 2.5
   --moe-aux-loss-coeff 0
   --moe-router-dtype fp32
   --moe-grouped-gemm
   --moe-permute-fusion
   --freeze-indexer
   --enable-experimental
)
