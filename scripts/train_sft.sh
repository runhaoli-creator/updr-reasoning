#!/usr/bin/env bash
# SFT training launcher for multi-GPU (8x Blackwell RTX PRO 6000)
set -euo pipefail

CONFIG="${1:-configs/exp/updr_qwen3_sft.yaml}"
NUM_GPUS="${2:-8}"
MASTER_PORT="${3:-29500}"

echo "=== UPDR SFT Training ==="
echo "Config: ${CONFIG}"
echo "GPUs: ${NUM_GPUS}"

# Option A: Accelerate launcher (recommended)
accelerate launch \
    --num_processes ${NUM_GPUS} \
    --mixed_precision bf16 \
    --multi_gpu \
    -m src.train_sft \
    --config ${CONFIG} \
    "${@:4}"

# Option B: torchrun (uncomment to use instead)
# torchrun \
#     --nproc_per_node=${NUM_GPUS} \
#     --master_port=${MASTER_PORT} \
#     -m src.train_sft \
#     --config ${CONFIG} \
#     "${@:4}"

# Option C: DeepSpeed (uncomment to use instead)
# deepspeed \
#     --num_gpus=${NUM_GPUS} \
#     --master_port=${MASTER_PORT} \
#     src/train_sft.py \
#     --config ${CONFIG} \
#     "${@:4}"
