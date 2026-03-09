"""Main benchmark evaluation runner."""
from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset_registry import DatasetRegistry
from src.eval.answer_parsers import get_answer_parser
from src.eval.calibration import compute_calibration_metrics
from src.eval.metrics import compute_all_metrics
from src.inference.adaptive_decode import AdaptiveDecodingConfig, adaptive_decode
from src.inference.run_generation import run_generation_on_dataset
from src.models.updr_model import UPDRModel
from src.utils.io import ensure_dir, write_json, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Dataset answer types
DATASET_ANSWER_TYPES = {
    "aime2024": "math",
    "math500": "math",
    "gpqa_diamond": "mc",
    "livecodebench": "code",
}


def evaluate_benchmark(
    model: UPDRModel,
    dataset_name: str,
    data_dir: str,
    decode_config: AdaptiveDecodingConfig,
    output_dir: str,
    prompt_mode: str = "updr_train",
    max_samples: int | None = None,
    device: torch.device | str = "cuda",
) -> dict:
    """Evaluate model on a single benchmark dataset.

    Returns:
        Dict of metric values.
    """
    logger.info(f"Evaluating on {dataset_name}")

    # Load dataset
    loader = DatasetRegistry.get_loader(dataset_name)
    records = loader(data_dir)
    answer_type = DATASET_ANSWER_TYPES.get(dataset_name, "math")

    # Run generation
    pred_path = Path(output_dir) / f"{dataset_name}_predictions.jsonl"
    predictions = run_generation_on_dataset(
        model=model,
        tokenizer=model.tokenizer,
        records=records,
        config=decode_config,
        prompt_mode=prompt_mode,
        output_path=str(pred_path),
        device=device,
        max_samples=max_samples,
    )

    # Compute metrics
    metrics = compute_all_metrics(predictions, answer_type=answer_type)
    calibration = compute_calibration_metrics(predictions, answer_type=answer_type)
    metrics.update(calibration)
    metrics["dataset"] = dataset_name

    # Save metrics
    metrics_path = Path(output_dir) / f"{dataset_name}_metrics.json"
    write_json(metrics, str(metrics_path))
    logger.info(f"{dataset_name}: accuracy={metrics['accuracy']:.4f}, avg_tokens={metrics['avg_output_tokens']:.1f}")

    return metrics


def evaluate_all_benchmarks(
    model: UPDRModel,
    data_dir: str,
    decode_config: AdaptiveDecodingConfig,
    output_dir: str,
    datasets: list[str] | None = None,
    prompt_mode: str = "updr_train",
    max_samples: int | None = None,
    device: torch.device | str = "cuda",
) -> dict[str, dict]:
    """Evaluate on all configured benchmarks.

    Returns:
        Dict mapping dataset name to metric dicts.
    """
    if datasets is None:
        datasets = list(DATASET_ANSWER_TYPES.keys())

    ensure_dir(output_dir)
    all_metrics = {}

    for ds_name in datasets:
        try:
            metrics = evaluate_benchmark(
                model=model,
                dataset_name=ds_name,
                data_dir=data_dir,
                decode_config=decode_config,
                output_dir=output_dir,
                prompt_mode=prompt_mode,
                max_samples=max_samples,
                device=device,
            )
            all_metrics[ds_name] = metrics
        except Exception as e:
            logger.error(f"Failed to evaluate {ds_name}: {e}")
            all_metrics[ds_name] = {"error": str(e)}

    # Save combined metrics
    write_json(all_metrics, str(Path(output_dir) / "all_metrics.json"))
    return all_metrics
