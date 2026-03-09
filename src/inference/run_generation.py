"""Batch generation runner for evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.data.prompting import build_prompt
from src.inference.adaptive_decode import AdaptiveDecodingConfig, adaptive_decode
from src.models.generation import GenerationMetadata
from src.utils.io import ensure_dir, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_generation_on_dataset(
    model,
    tokenizer: PreTrainedTokenizer,
    records: list[dict],
    config: AdaptiveDecodingConfig,
    prompt_mode: str = "updr_train",
    output_path: str | Path | None = None,
    device: torch.device | str = "cuda",
    max_samples: int | None = None,
) -> list[dict]:
    """Run generation on a list of evaluation records.

    Args:
        model: UPDR model.
        tokenizer: Tokenizer.
        records: List of unified dataset records.
        config: Decoding config.
        prompt_mode: Prompt template to use ("direct", "cot", "updr_train").
        output_path: Path to save JSONL predictions.
        device: Device.
        max_samples: Optional limit on number of samples.

    Returns:
        List of prediction dicts with generation metadata.
    """
    predictions = []
    if max_samples:
        records = records[:max_samples]

    for i, record in enumerate(tqdm(records, desc="Generating")):
        prompt = build_prompt(
            question=record["question"],
            mode=prompt_mode,
            choices=record.get("choices"),
            dataset_name=record.get("dataset_name", ""),
        )

        meta = adaptive_decode(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            config=config,
            device=device,
        )

        pred = {
            "id": record.get("id", str(i)),
            "dataset_name": record.get("dataset_name", ""),
            "question": record["question"],
            "ground_truth": record.get("ground_truth", ""),
            "predicted_answer": meta.final_answer,
            "full_generation": meta.full_text,
            "trigger_fired": meta.trigger_fired,
            "trigger_position": meta.trigger_position,
            "num_repair_loops": meta.num_repair_loops,
            "output_token_count": meta.output_token_count,
            "sections": meta.sections,
        }
        predictions.append(pred)

    if output_path:
        ensure_dir(Path(output_path).parent)
        write_jsonl(predictions, output_path)
        logger.info(f"Saved {len(predictions)} predictions to {output_path}")

    return predictions
