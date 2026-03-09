"""Evaluation entry point."""
from __future__ import annotations

import os

import torch

from src.eval.benchmark_eval import evaluate_all_benchmarks
from src.inference.adaptive_decode import AdaptiveDecodingConfig
from src.models.updr_model import UPDRModel
from src.utils.config import parse_args_with_config
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


def main():
    cfg = parse_args_with_config()
    set_seed(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    logger.info(f"Loading model from: {cfg.model.name_or_path}")
    checkpoint_dir = cfg.model.name_or_path
    has_auxiliary_heads = any(
        os.path.exists(os.path.join(checkpoint_dir, filename))
        for filename in ["trigger_head.pt", "action_head.pt"]
    )
    if has_auxiliary_heads:
        model = UPDRModel.from_pretrained(
            checkpoint_dir,
            use_trigger_head=cfg.model.get("use_trigger_head", True),
            use_action_head=cfg.model.get("use_action_head", True),
            torch_dtype=cfg.model.get("torch_dtype", "bfloat16"),
            use_flash_attention=cfg.model.get("use_flash_attention", False),
        )
    else:
        model = UPDRModel(
            model_name_or_path=cfg.model.name_or_path,
            use_trigger_head=cfg.model.get("use_trigger_head", True),
            use_action_head=cfg.model.get("use_action_head", True),
            torch_dtype=cfg.model.get("torch_dtype", "bfloat16"),
            use_flash_attention=cfg.model.get("use_flash_attention", False),
        )
    model = model.to(device)
    model.eval()

    # Decode config
    decode_cfg = cfg.get("inference", {})
    decode_config = AdaptiveDecodingConfig(
        max_new_tokens=decode_cfg.get("max_new_tokens", 2048),
        max_repair_loops=decode_cfg.get("max_repair_loops", 2),
        entropy_threshold=decode_cfg.get("entropy_threshold", 2.0),
        margin_threshold=decode_cfg.get("margin_threshold", 1.0),
        use_trigger_head=cfg.model.get("use_trigger_head", True),
        trigger_head_threshold=decode_cfg.get("trigger_head_threshold", 0.5),
        temperature=decode_cfg.get("temperature", 0.6),
        top_p=decode_cfg.get("top_p", 0.95),
        mode=decode_cfg.get("mode", "adaptive"),
    )

    # Run evaluation
    results = evaluate_all_benchmarks(
        model=model,
        data_dir=cfg.data.data_dir,
        decode_config=decode_config,
        output_dir=cfg.eval.output_dir,
        datasets=cfg.eval.get("datasets", None),
        prompt_mode=cfg.eval.get("prompt_mode", "updr_train"),
        max_samples=cfg.eval.get("max_samples", None),
        device=device,
    )

    # Generate tables
    from src.eval.tables import (
        build_main_benchmark_table,
        build_budget_table,
        build_calibration_table,
    )

    model_name = cfg.get("run_name", "updr")
    table_results = {model_name: results}
    build_main_benchmark_table(table_results, cfg.eval.output_dir)
    build_budget_table(table_results, cfg.eval.output_dir)
    build_calibration_table(table_results, cfg.eval.output_dir)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
