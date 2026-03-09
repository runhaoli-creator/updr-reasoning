"""Evaluation metrics for UPDR."""
from __future__ import annotations

from typing import Optional

import numpy as np


def accuracy(predictions: list[dict], answer_type: str = "math") -> float:
    """Compute exact-match accuracy."""
    from src.eval.answer_parsers import check_answer_correct

    if not predictions:
        return 0.0

    correct = sum(
        1 for p in predictions
        if check_answer_correct(
            p.get("predicted_answer", ""),
            p.get("ground_truth", ""),
            answer_type,
            full_generation=p.get("full_generation", ""),
        )
    )
    return correct / len(predictions)


def average_output_tokens(predictions: list[dict]) -> float:
    """Compute average output token count."""
    if not predictions:
        return 0.0
    return np.mean([p.get("output_token_count", 0) for p in predictions])


def trigger_rate(predictions: list[dict]) -> float:
    """Fraction of examples where the trigger fired."""
    if not predictions:
        return 0.0
    return np.mean([1.0 if p.get("trigger_fired", False) else 0.0 for p in predictions])


def trigger_precision_recall(predictions: list[dict], answer_type: str = "math") -> dict:
    """Compute trigger precision and recall for failure prediction.

    Trigger should fire on incorrect examples (true positive).
    Trigger should not fire on correct examples (true negative).
    """
    from src.eval.answer_parsers import check_answer_correct

    tp = fp = tn = fn = 0
    for p in predictions:
        is_correct = check_answer_correct(
            p.get("predicted_answer", ""), p.get("ground_truth", ""), answer_type,
            full_generation=p.get("full_generation", ""),
        )
        triggered = p.get("trigger_fired", False)

        if not is_correct and triggered:
            tp += 1
        elif is_correct and triggered:
            fp += 1
        elif is_correct and not triggered:
            tn += 1
        elif not is_correct and not triggered:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def repair_success_rate(predictions: list[dict], answer_type: str = "math") -> float:
    """Among examples where trigger fired, fraction that ended up correct."""
    from src.eval.answer_parsers import check_answer_correct

    triggered = [p for p in predictions if p.get("trigger_fired", False)]
    if not triggered:
        return 0.0

    correct_after_repair = sum(
        1 for p in triggered
        if check_answer_correct(p.get("predicted_answer", ""), p.get("ground_truth", ""), answer_type,
                                full_generation=p.get("full_generation", ""))
    )
    return correct_after_repair / len(triggered)


def accuracy_by_difficulty(
    predictions: list[dict],
    difficulty_key: str = "difficulty_meta",
    answer_type: str = "math",
) -> dict[str, float]:
    """Compute accuracy split by difficulty level."""
    from src.eval.answer_parsers import check_answer_correct
    from collections import defaultdict

    groups = defaultdict(list)
    for p in predictions:
        diff = p.get(difficulty_key, {})
        level = diff.get("level", "unknown") if isinstance(diff, dict) else str(diff)
        groups[level].append(p)

    return {
        level: accuracy(preds, answer_type)
        for level, preds in groups.items()
    }


def accuracy_under_budget(
    predictions: list[dict],
    budget: int,
    answer_type: str = "math",
) -> float:
    """Compute accuracy only for predictions within token budget."""
    from src.eval.answer_parsers import check_answer_correct

    within_budget = [p for p in predictions if p.get("output_token_count", 0) <= budget]
    if not within_budget:
        return 0.0

    correct = sum(
        1 for p in within_budget
        if check_answer_correct(p.get("predicted_answer", ""), p.get("ground_truth", ""), answer_type,
                                full_generation=p.get("full_generation", ""))
    )
    return correct / len(within_budget)


def compute_all_metrics(predictions: list[dict], answer_type: str = "math") -> dict:
    """Compute all standard metrics for a prediction set."""
    metrics = {
        "accuracy": accuracy(predictions, answer_type),
        "avg_output_tokens": average_output_tokens(predictions),
        "trigger_rate": trigger_rate(predictions),
        "repair_success_rate": repair_success_rate(predictions, answer_type),
        "n_samples": len(predictions),
    }

    # Trigger precision/recall
    tr = trigger_precision_recall(predictions, answer_type)
    metrics.update({f"trigger_{k}": v for k, v in tr.items()})

    # Budget accuracy
    for budget in [256, 512, 1024]:
        metrics[f"accuracy_budget_{budget}"] = accuracy_under_budget(predictions, budget, answer_type)

    return metrics
