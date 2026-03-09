"""Table generation for experiment results."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.io import read_json, save_csv, save_markdown_table


def build_main_benchmark_table(
    results: dict[str, dict[str, dict]],
    output_dir: str,
) -> pd.DataFrame:
    """Build main benchmark comparison table.

    Args:
        results: Dict mapping model_name -> {dataset_name: metrics_dict}.
        output_dir: Where to save CSV and Markdown.

    Returns:
        DataFrame with the table.
    """
    rows = []
    for model_name, datasets in results.items():
        row = {"model": model_name}
        for ds_name, metrics in datasets.items():
            if isinstance(metrics, dict) and "accuracy" in metrics:
                row[ds_name] = f"{metrics['accuracy']:.4f}"
                row[f"{ds_name}_tokens"] = metrics.get("avg_output_tokens", "")
        # Aggregate columns
        if any(ds in datasets for ds in ["aime2024", "math500", "gpqa_diamond", "livecodebench"]):
            accs = []
            for ds in ["aime2024", "math500", "gpqa_diamond", "livecodebench"]:
                if ds in datasets and isinstance(datasets[ds], dict) and "accuracy" in datasets[ds]:
                    accs.append(datasets[ds]["accuracy"])
            row["avg_accuracy"] = f"{sum(accs)/len(accs):.4f}" if accs else ""

            # Avg tokens across datasets
            tokens = []
            for ds in datasets:
                if isinstance(datasets[ds], dict) and "avg_output_tokens" in datasets[ds]:
                    tokens.append(datasets[ds]["avg_output_tokens"])
            row["avg_tokens"] = f"{sum(tokens)/len(tokens):.1f}" if tokens else ""

            # Trigger rate
            trs = []
            for ds in datasets:
                if isinstance(datasets[ds], dict) and "trigger_rate" in datasets[ds]:
                    trs.append(datasets[ds]["trigger_rate"])
            row["trigger_rate"] = f"{sum(trs)/len(trs):.4f}" if trs else ""

            # Repair success
            rss = []
            for ds in datasets:
                if isinstance(datasets[ds], dict) and "repair_success_rate" in datasets[ds]:
                    rss.append(datasets[ds]["repair_success_rate"])
            row["repair_success"] = f"{sum(rss)/len(rss):.4f}" if rss else ""

        rows.append(row)

    df = pd.DataFrame(rows)
    save_csv(df, Path(output_dir) / "main_benchmark_table.csv")
    save_markdown_table(df, Path(output_dir) / "main_benchmark_table.md")
    return df


def build_budget_table(
    results: dict[str, dict[str, dict]],
    output_dir: str,
    budgets: list[int] = [256, 512, 1024],
) -> pd.DataFrame:
    """Build fixed-budget accuracy table."""
    rows = []
    for model_name, datasets in results.items():
        row = {"model": model_name}
        for budget in budgets:
            budget_accs = []
            for ds_name, metrics in datasets.items():
                if isinstance(metrics, dict):
                    key = f"accuracy_budget_{budget}"
                    if key in metrics:
                        budget_accs.append(metrics[key])
            if budget_accs:
                row[f"budget_{budget}"] = f"{sum(budget_accs)/len(budget_accs):.4f}"
        rows.append(row)

    df = pd.DataFrame(rows)
    save_csv(df, Path(output_dir) / "budget_table.csv")
    save_markdown_table(df, Path(output_dir) / "budget_table.md")
    return df


def build_calibration_table(
    results: dict[str, dict[str, dict]],
    output_dir: str,
) -> pd.DataFrame:
    """Build calibration metrics table."""
    rows = []
    for model_name, datasets in results.items():
        row = {"model": model_name}
        aurocs, auprcs, eces, briers = [], [], [], []
        for ds_name, metrics in datasets.items():
            if isinstance(metrics, dict):
                if "trigger_auroc" in metrics:
                    aurocs.append(metrics["trigger_auroc"])
                if "trigger_auprc" in metrics:
                    auprcs.append(metrics["trigger_auprc"])
                if "ece" in metrics:
                    eces.append(metrics["ece"])
                if "brier" in metrics:
                    briers.append(metrics["brier"])

        row["trigger_auroc"] = f"{sum(aurocs)/len(aurocs):.4f}" if aurocs else ""
        row["trigger_auprc"] = f"{sum(auprcs)/len(auprcs):.4f}" if auprcs else ""
        row["ece"] = f"{sum(eces)/len(eces):.4f}" if eces else ""
        row["brier"] = f"{sum(briers)/len(briers):.4f}" if briers else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    save_csv(df, Path(output_dir) / "calibration_table.csv")
    save_markdown_table(df, Path(output_dir) / "calibration_table.md")
    return df


def build_ablation_table(
    results: dict[str, dict[str, dict]],
    output_dir: str,
) -> pd.DataFrame:
    """Build ablation study table."""
    rows = []
    for variant_name, datasets in results.items():
        row = {"variant": variant_name}
        accs, tokens = [], []
        for ds_name, metrics in datasets.items():
            if isinstance(metrics, dict):
                if "accuracy" in metrics:
                    accs.append(metrics["accuracy"])
                if "avg_output_tokens" in metrics:
                    tokens.append(metrics["avg_output_tokens"])
        row["avg_accuracy"] = f"{sum(accs)/len(accs):.4f}" if accs else ""
        row["avg_tokens"] = f"{sum(tokens)/len(tokens):.1f}" if tokens else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    save_csv(df, Path(output_dir) / "ablation_table.csv")
    save_markdown_table(df, Path(output_dir) / "ablation_table.md")
    return df
