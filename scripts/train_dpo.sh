#!/usr/bin/env bash
# DPO training launcher
set -euo pipefail

CONFIG="${1:-configs/exp/updr_qwen3_dpo.yaml}"
NUM_GPUS="${2:-8}"

echo "=== UPDR DPO Training ==="
echo "Config: ${CONFIG}"
echo "GPUs: ${NUM_GPUS}"

accelerate launch \
    --num_processes ${NUM_GPUS} \
    --mixed_precision bf16 \
    --multi_gpu \
    -m src.train_dpo \
    --config ${CONFIG} \
    "${@:3}"
