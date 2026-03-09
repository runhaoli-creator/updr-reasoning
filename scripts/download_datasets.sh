#!/usr/bin/env bash
# Download raw datasets for UPDR
set -euo pipefail

DATA_DIR="${1:-data/raw}"
mkdir -p "${DATA_DIR}"

echo "=== Downloading datasets ==="

# MATH-500: from HuggingFace datasets
echo "[1/4] MATH-500..."
python -c "
from datasets import load_dataset
ds = load_dataset('HuggingFaceH4/MATH-500', split='test')
ds.to_json('${DATA_DIR}/math500_raw.jsonl')
print(f'  Saved {len(ds)} examples')
" 2>/dev/null || echo "  MATH-500 download failed (check HF access)"

# GPQA Diamond: from HuggingFace
echo "[2/4] GPQA Diamond..."
python -c "
from datasets import load_dataset
ds = load_dataset('Idavidrein/gpqa', 'gpqa_diamond', split='train')
ds.to_json('${DATA_DIR}/gpqa_diamond_raw.jsonl')
print(f'  Saved {len(ds)} examples')
" 2>/dev/null || echo "  GPQA download failed (may need auth)"

# AIME 2024: typically small, often manually curated
echo "[3/4] AIME 2024..."
python -c "
from datasets import load_dataset
try:
    ds = load_dataset('AI-MO/aimo-validation-aime', split='train')
    ds.to_json('${DATA_DIR}/aime2024_raw.jsonl')
    print(f'  Saved {len(ds)} examples')
except Exception as e:
    print(f'  AIME 2024 download failed: {e}')
    print('  You may need to manually prepare AIME 2024 data.')
" 2>/dev/null || echo "  AIME download requires manual preparation"

# LiveCodeBench: scaffold
echo "[4/4] LiveCodeBench..."
python -c "
from datasets import load_dataset
try:
    ds = load_dataset('livecodebench/livecodebench', split='test')
    ds.to_json('${DATA_DIR}/livecodebench_raw.jsonl')
    print(f'  Saved {len(ds)} examples')
except Exception as e:
    print(f'  LiveCodeBench download failed: {e}')
    print('  You may need to manually prepare LiveCodeBench data.')
" 2>/dev/null || echo "  LiveCodeBench requires manual preparation"

echo "=== Download complete. Raw files in ${DATA_DIR} ==="
