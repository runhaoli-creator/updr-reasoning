#!/usr/bin/env bash
# Main evaluation launcher
set -euo pipefail

CONFIG="${1:-configs/exp/updr_qwen3_eval.yaml}"

echo "=== UPDR Evaluation ==="
echo "Config: ${CONFIG}"

python -m src.run_eval --config ${CONFIG} "${@:2}"
