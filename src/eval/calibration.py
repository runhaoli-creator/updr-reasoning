"""Calibration metrics: ECE, Brier, AUROC, AUPRC for trigger head."""
from __future__ import annotations

from typing import Optional

import numpy as np


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        confidences: Model confidence for each prediction (e.g., 1 - trigger_prob).
        accuracies: Binary correctness for each prediction.
        num_bins: Number of calibration bins.

    Returns:
        ECE value.
    """
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    total = len(confidences)

    for i in range(num_bins):
        mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
        if i == num_bins - 1:
            mask = (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])

        if mask.sum() == 0:
            continue

        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() / total * abs(bin_acc - bin_conf)

    return ece


def brier_score(
    confidences: np.ndarray,
    accuracies: np.ndarray,
) -> float:
    """Compute Brier score."""
    return np.mean((confidences - accuracies) ** 2)


def compute_auroc_auprc(
    trigger_scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute AUROC and AUPRC for trigger head evaluation.

    Args:
        trigger_scores: Trigger probabilities (higher = more likely to trigger).
        labels: Binary labels (1 = actually incorrect / needs trigger).

    Returns:
        Dict with auroc and auprc.
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    try:
        auroc = roc_auc_score(labels, trigger_scores)
    except ValueError:
        auroc = 0.0

    try:
        auprc = average_precision_score(labels, trigger_scores)
    except ValueError:
        auprc = 0.0

    return {"auroc": auroc, "auprc": auprc}


def compute_calibration_metrics(
    predictions: list[dict],
    answer_type: str = "math",
) -> dict[str, float]:
    """Compute all calibration metrics from predictions.

    Predictions should have 'trigger_fired' and 'predicted_answer' / 'ground_truth'.
    """
    from src.eval.answer_parsers import check_answer_correct

    if not predictions:
        return {"ece": 0.0, "brier": 0.0, "trigger_auroc": 0.0, "trigger_auprc": 0.0}

    accuracies = np.array([
        1.0 if check_answer_correct(p.get("predicted_answer", ""), p.get("ground_truth", ""), answer_type,
                                    full_generation=p.get("full_generation", ""))
        else 0.0
        for p in predictions
    ])

    # Use trigger_fired as a binary score for now (can use trigger_prob if available)
    trigger_scores = np.array([
        1.0 if p.get("trigger_fired", False) else 0.0
        for p in predictions
    ])

    # Confidence = 1 - trigger_score (if triggered, model is less confident)
    confidences = 1.0 - trigger_scores

    metrics = {
        "ece": expected_calibration_error(confidences, accuracies),
        "brier": brier_score(confidences, accuracies),
    }

    # AUROC/AUPRC: trigger should predict incorrectness
    incorrect_labels = 1.0 - accuracies
    auroc_auprc = compute_auroc_auprc(trigger_scores, incorrect_labels)
    metrics.update({f"trigger_{k}": v for k, v in auroc_auprc.items()})

    return metrics
