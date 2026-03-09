# UPDR: Uncertainty-Prompted Debate and Repair

**Adaptive Compute Allocation for Language Model Reasoning via Internal Multi-Persona Distillation**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## Overview

UPDR is a framework that teaches a language model to **adaptively allocate reasoning compute** by distilling structured multi-persona debate into a single model. Instead of applying the same expensive chain-of-thought process to every problem, UPDR learns **when** to deliberate and **how** to structure its reasoning.

**Key idea:** The model drafts an initial solution, then *autonomously decides* whether to trigger an internal debate cycle (critique → verify → repair) based on its own uncertainty. Easy problems get a quick answer; hard problems get structured deliberation.

### Results (Qwen3-8B)

| Benchmark | Base Model | UPDR | Δ |
|-----------|-----------|------|---|
| **AIME 2024** (competition math) | 23.3% | **30.0%** | **+6.7** |
| **MATH-500** (diverse math) | 81.4% | 78.4% | −3.0 |
| **GPQA Diamond** (graduate science) | 94.9% | 82.8% | −12.1 |

UPDR achieves the largest gains on the hardest benchmark (AIME), where structured reasoning matters most.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        UPDR Model                               │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Base LM (e.g., Qwen3-8B)                    │   │
│  │              + 12 Special Tokens + LoRA                   │   │
│  └──────────────┬───────────────────────────┬───────────────┘   │
│                 │ hidden states              │                   │
│           ┌─────▼─────┐              ┌──────▼──────┐            │
│           │  Trigger   │              │   Action    │            │
│           │   Head     │              │    Head     │            │
│           │ (binary)   │              │ (5-class)   │            │
│           └─────┬─────┘              └──────┬──────┘            │
│                 │                           │                    │
│        "Should I debate?"          "What phase next?"            │
│         (uncertain/not)        (critique/verify/repair/          │
│                                  finalize/continue)              │
└─────────────────────────────────────────────────────────────────┘
```

### Six Reasoning Phases

UPDR defines six structured phases, each delimited by special tokens:

| Phase | Tokens | Purpose |
|-------|--------|---------|
| **Draft** | `<draft>` ... `</draft>` | Initial solution attempt |
| **Uncertainty** | `<uncertain>` ... `</uncertain>` | Identifies where the draft may be wrong |
| **Critique** | `<critic>` ... `</critic>` | Devil's advocate analysis of the draft |
| **Verification** | `<verify>` ... `</verify>` | Independent re-derivation / sanity check |
| **Repair** | `<repair>` ... `</repair>` | Corrected reasoning addressing identified issues |
| **Final** | `<final>` ... `</final>` | Consolidated final answer |

### Adaptive Behavior

- **Easy problems:** `<draft>` → `</draft>` → `<final>` → `</final>` (skip debate, ~100-200 tokens)
- **Hard problems:** Full cycle through all six phases (~800-1024 tokens)
- The model learns to **autonomously** decide which path to take during generation.

---

## Project Structure

```
updr_release/
├── README.md                          # This file
├── LICENSE                            # Apache 2.0
├── pyproject.toml                     # Package config & dependencies
├── .gitignore
│
├── src/                               # Core source code
│   ├── models/                        # Model architecture
│   │   ├── updr_model.py              # Main UPDRModel: base LM + trigger/action heads
│   │   ├── trigger_head.py            # Binary MLP: predict uncertainty triggering
│   │   ├── action_head.py             # 5-class MLP: predict next reasoning action
│   │   ├── special_tokens.py          # 12 special token definitions & registration
│   │   └── generation.py              # GenerationMetadata dataclass
│   │
│   ├── training/                      # Training loops
│   │   ├── sft_trainer.py             # SFT with joint LM + trigger + action loss
│   │   ├── dpo_trainer.py             # DPO preference optimization
│   │   ├── losses.py                  # Loss functions (joint SFT, DPO)
│   │   └── budget_regularization.py   # Token budget & trigger rate penalties
│   │
│   ├── inference/                     # Inference & decoding
│   │   ├── adaptive_decode.py         # Core adaptive decoding (4 modes)
│   │   └── run_generation.py          # Batch generation over eval datasets
│   │
│   ├── data/                          # Data loading & preprocessing
│   │   ├── unified_dataset.py         # UPDRDataset + EvalDataset
│   │   ├── collators.py               # Batch collation with padding
│   │   ├── prompting.py               # Prompt templates (direct/cot/updr)
│   │   ├── dataset_registry.py        # Dataset loader registry
│   │   └── preprocess_utils.py        # Answer normalization utilities
│   │
│   ├── eval/                          # Evaluation
│   │   ├── answer_parsers.py          # Answer extraction from model outputs
│   │   ├── benchmark_eval.py          # Run evaluation on benchmarks
│   │   ├── metrics.py                 # Accuracy, trigger stats, difficulty analysis
│   │   ├── calibration.py             # ECE, Brier, AUROC for trigger head
│   │   └── tables.py                  # Result table generation
│   │
│   ├── teacher/                       # Teacher trace generation
│   │   ├── base_teacher.py            # Abstract teacher interface
│   │   ├── cached_teacher.py          # Load pre-generated traces from JSONL
│   │   ├── api_teacher_stub.py        # Stub for API-based teachers
│   │   └── local_teacher_stub.py      # Stub for local HF model teachers
│   │
│   ├── utils/                         # Utilities
│   │   ├── config.py                  # OmegaConf config management
│   │   ├── dist.py                    # Distributed training helpers
│   │   ├── io.py                      # File I/O primitives
│   │   ├── logging.py                 # Rank-aware logging
│   │   └── seed.py                    # Reproducibility seed setting
│   │
│   ├── train_sft.py                   # Entry point: SFT training
│   ├── train_dpo.py                   # Entry point: DPO training
│   └── run_eval.py                    # Entry point: Evaluation
│
├── configs/                           # Configuration files
│   ├── exp/                           # Full experiment configs
│   │   ├── updr_qwen3_sft.yaml       # UPDR SFT on Qwen3-8B
│   │   ├── updr_qwen3_dpo.yaml       # UPDR DPO on Qwen3-8B
│   │   └── updr_qwen3_eval.yaml      # UPDR evaluation
│   ├── model/qwen3_8b.yaml           # Model config
│   ├── train/sft_default.yaml         # SFT hyperparameters
│   ├── train/dpo_default.yaml         # DPO hyperparameters
│   ├── train/budget_default.yaml      # Budget regularization weights
│   ├── inference/default.yaml         # Inference parameters
│   ├── data/default.yaml              # Data paths & settings
│   ├── eval/default.yaml              # Evaluation settings
│   └── lora/default.yaml              # LoRA configuration
│
├── scripts/                           # Pipeline scripts
│   ├── download_datasets.sh           # Download raw benchmark data
│   ├── preprocess_math500.py          # Preprocess MATH-500
│   ├── preprocess_gpqa.py             # Preprocess GPQA Diamond
│   ├── preprocess_aime.py             # Preprocess AIME 2024
│   ├── build_structured_traces.py     # Generate teacher traces
│   ├── build_preference_pairs.py      # Build DPO preference pairs
│   ├── train_sft.sh                   # Multi-GPU SFT launcher
│   ├── train_dpo.sh                   # Multi-GPU DPO launcher
│   └── eval_main.sh                   # Evaluation launcher
│
├── tests/                             # Unit tests
│   ├── test_adaptive_decode.py
│   ├── test_answer_parsers.py
│   ├── test_heads.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   ├── test_prompting.py
│   ├── test_special_tokens.py
│   └── ...
│
└── paper/                             # COLM 2026 paper
    ├── updr_colm2026.tex              # Main paper LaTeX
    ├── references.bib                 # Bibliography
    ├── colm2026_conference.sty        # COLM 2026 style file
    ├── colm2026_conference.bst        # Bibliography style
    └── ...
```

---

## Installation

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.1 with CUDA support
- GPU: ≥ 48 GB VRAM recommended (tested on NVIDIA RTX PRO 6000)

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-org>/updr.git
cd updr

# Create conda environment
conda create -n updr python=3.11 -y
conda activate updr

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install transformers>=4.40.0 \
            accelerate>=0.28.0 \
            peft>=0.10.0 \
            datasets>=2.18.0 \
            omegaconf>=2.3.0 \
            scikit-learn \
            pandas \
            tqdm

# Install package in development mode
pip install -e .
```

---

## Quick Start

### Full Pipeline (4 steps)

```bash
# Step 1: Download and preprocess data
bash scripts/download_datasets.sh data/raw
python scripts/preprocess_math500.py --input data/raw/math500_raw.jsonl --output data/processed/math500.jsonl
python scripts/preprocess_gpqa.py --input data/raw/gpqa_diamond_raw.jsonl --output data/processed/gpqa_diamond.jsonl
python scripts/preprocess_aime.py --input data/raw/aime2024_raw.jsonl --output data/processed/aime2024.jsonl

# Step 2: Generate structured training traces
python scripts/build_structured_traces.py \
    --data_dir data/processed \
    --output_dir data/processed \
    --teacher_mode cached \
    --cache_path data/traces/teacher_traces.jsonl

# Step 3: Train (SFT → DPO)
bash scripts/train_sft.sh configs/exp/updr_qwen3_sft.yaml 8   # 8 GPUs
bash scripts/train_dpo.sh configs/exp/updr_qwen3_dpo.yaml 8   # 8 GPUs

# Step 4: Evaluate
bash scripts/eval_main.sh configs/exp/updr_qwen3_eval.yaml
```

### Single-GPU Quick Test

```bash
# SFT on 1 GPU with reduced batch
python -m src.train_sft \
    --config configs/exp/updr_qwen3_sft.yaml \
    train.per_device_batch_size=1 \
    train.gradient_accumulation_steps=32 \
    train.num_epochs=1

# Evaluate
python -m src.run_eval \
    --config configs/exp/updr_qwen3_eval.yaml \
    eval.datasets='[math500]' \
    eval.max_samples=50
```

---

## Training Pipeline

UPDR training consists of three stages:

### Stage 1: Teacher Trace Generation

A large teacher model (e.g., Qwen2.5-72B) generates structured reasoning traces:

```
<draft> [initial reasoning attempt] </draft>
<uncertain> [identified confusion points] </uncertain>
<critic> [challenge to the draft] </critic>
<verify> [independent verification] </verify>
<repair> [corrected reasoning] </repair>
<final> [consolidated answer] </final>
```

### Stage 2: Supervised Fine-Tuning (SFT)

The student model is trained with a joint loss:

$$\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda_t \cdot \mathcal{L}_{\text{trigger}} + \lambda_a \cdot \mathcal{L}_{\text{action}} + \lambda_b \cdot \mathcal{L}_{\text{budget}}$$

| Component | Loss | Weight |
|-----------|------|--------|
| Language modeling | Causal LM cross-entropy | 1.0 |
| Trigger head | Binary CE (detect uncertainty) | λ_t = 0.5 |
| Action head | 5-class CE (phase transitions) | λ_a = 0.3 |
| Budget regularization | Trigger rate + token count + repair length | λ_b = 1.0 |

**Key hyperparameters:**
- LoRA: r=16, α=32, targeting all linear projections
- Learning rate: 2×10⁻⁵ with cosine annealing
- 2-3 epochs, effective batch size 64
- BF16 mixed precision

### Stage 3: DPO Alignment (Optional)

Preference pairs where *chosen* = correct + efficient reasoning, *rejected* = incorrect or unnecessarily verbose:

- β = 0.1, 1 epoch, learning rate 5×10⁻⁶

---

## Inference

UPDR supports four inference modes:

| Mode | Description | Use Case |
|------|-------------|----------|
| `direct` | Immediate answer, no reasoning | Fast baseline |
| `cot` | Standard chain-of-thought | CoT comparison |
| `always_debate` | Full 6-phase cycle on every problem | Upper-bound on debate |
| **`adaptive`** | **Debate only when uncertain** | **UPDR (recommended)** |

### Running Inference

```python
from src.inference.adaptive_decode import adaptive_decode, AdaptiveDecodingConfig

config = AdaptiveDecodingConfig(
    mode="adaptive",          # Use adaptive triggering
    temperature=0.6,
    top_p=0.95,
    max_new_tokens=1024,
    entropy_threshold=2.0,    # Uncertainty signal thresholds
    margin_threshold=1.0,
    trigger_head_threshold=0.5,
)

result = adaptive_decode(
    model=model,
    tokenizer=tokenizer,
    prompt="Solve: What is the remainder when 183 is divided by 15?",
    config=config,
)

print(f"Answer: {result.final_answer}")
print(f"Trigger fired: {result.trigger_fired}")
print(f"Tokens used: {result.output_token_count}")
```

---

## Configuration

All settings are managed via YAML configs with OmegaConf. Override any setting from the command line:

```bash
python -m src.train_sft \
    --config configs/exp/updr_qwen3_sft.yaml \
    model.name_or_path="mistralai/Mistral-7B-Instruct-v0.3" \
    train.num_epochs=2 \
    train.learning_rate=1e-5
```

### Key Config Files

| File | Purpose |
|------|---------|
| `configs/exp/updr_qwen3_sft.yaml` | Full SFT experiment config |
| `configs/exp/updr_qwen3_dpo.yaml` | Full DPO experiment config |
| `configs/exp/updr_qwen3_eval.yaml` | Full evaluation config |
| `configs/model/qwen3_8b.yaml` | Model architecture settings |
| `configs/train/sft_default.yaml` | SFT hyperparameter defaults |
| `configs/lora/default.yaml` | LoRA configuration |
| `configs/inference/default.yaml` | Inference parameters |

---

## Evaluation Benchmarks

| Benchmark | Domain | Size | Answer Type |
|-----------|--------|------|-------------|
| **AIME 2024** | Competition mathematics | 30 | Numeric (\\boxed{}) |
| **MATH-500** | Diverse mathematics | 500 | Numeric (\\boxed{}) |
| **GPQA Diamond** | Graduate-level science | 198 | Multiple choice (A–D) |

### Metrics

- **Accuracy**: Exact-match after answer normalization
- **Trigger rate**: Fraction of problems where `<uncertain>` was generated
- **Trigger precision/recall/F1**: Quality of uncertainty detection
- **Repair success rate**: Fraction of triggered problems answered correctly
- **Accuracy by difficulty**: Stratified performance (easy/medium/hard)
- **Calibration**: ECE, Brier score, AUROC for trigger head

---

## Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_heads.py -v
pytest tests/test_losses.py -v
pytest tests/test_adaptive_decode.py -v
```

---

## Applying to a New Model

To apply UPDR to a different base model:

1. **Create a model config** in `configs/model/`:
   ```yaml
   name_or_path: "your-org/your-model"
   use_trigger_head: true
   use_action_head: true
   torch_dtype: "bfloat16"
   ```

2. **Create an experiment config** in `configs/exp/`:
   ```yaml
   model:
     name_or_path: "your-org/your-model"
     use_trigger_head: true
     use_action_head: true
   # ... (copy from updr_qwen3_sft.yaml and modify)
   ```

3. **Run training:**
   ```bash
   bash scripts/train_sft.sh configs/exp/your_model_sft.yaml
   ```

The LoRA targets may need adjustment depending on the model architecture (check layer names with `model.named_modules()`).

---

## Citation

If you use UPDR in your research, please cite:

```bibtex
@inproceedings{updr2026,
  title={Uncertainty-Prompted Debate and Repair ({UPDR}): Adaptive Compute 
         Allocation for Language Model Reasoning via Internal Multi-Persona 
         Distillation},
  author={Anonymous},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026}
}
```

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
