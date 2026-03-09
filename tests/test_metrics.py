"""Tests for evaluation metrics."""
import pytest
import numpy as np

from src.eval.metrics import (
    accuracy,
    average_output_tokens,
    trigger_rate,
    trigger_precision_recall,
    repair_success_rate,
    accuracy_under_budget,
)
from src.eval.calibration import expected_calibration_error, brier_score


class TestAccuracy:
    def test_all_correct(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42"},
            {"predicted_answer": "7", "ground_truth": "7"},
        ]
        assert accuracy(preds, "math") == 1.0

    def test_half_correct(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42"},
            {"predicted_answer": "7", "ground_truth": "8"},
        ]
        assert accuracy(preds, "math") == 0.5

    def test_empty(self):
        assert accuracy([], "math") == 0.0


class TestTriggerRate:
    def test_all_triggered(self):
        preds = [
            {"trigger_fired": True},
            {"trigger_fired": True},
        ]
        assert trigger_rate(preds) == 1.0

    def test_none_triggered(self):
        preds = [
            {"trigger_fired": False},
            {"trigger_fired": False},
        ]
        assert trigger_rate(preds) == 0.0

    def test_half_triggered(self):
        preds = [
            {"trigger_fired": True},
            {"trigger_fired": False},
        ]
        assert trigger_rate(preds) == 0.5


class TestTriggerPrecisionRecall:
    def test_perfect_trigger(self):
        """Trigger fires on all incorrect, not on correct."""
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "trigger_fired": False},  # TN
            {"predicted_answer": "7", "ground_truth": "8", "trigger_fired": True},   # TP
        ]
        result = trigger_precision_recall(preds, "math")
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0

    def test_no_triggers(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "trigger_fired": False},
            {"predicted_answer": "7", "ground_truth": "8", "trigger_fired": False},
        ]
        result = trigger_precision_recall(preds, "math")
        assert result["precision"] == 0.0
        assert result["recall"] == 0.0


class TestRepairSuccess:
    def test_successful_repair(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "trigger_fired": True},
        ]
        assert repair_success_rate(preds, "math") == 1.0

    def test_failed_repair(self):
        preds = [
            {"predicted_answer": "7", "ground_truth": "42", "trigger_fired": True},
        ]
        assert repair_success_rate(preds, "math") == 0.0

    def test_no_triggers(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "trigger_fired": False},
        ]
        assert repair_success_rate(preds, "math") == 0.0


class TestAccuracyUnderBudget:
    def test_within_budget(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "output_token_count": 100},
            {"predicted_answer": "7", "ground_truth": "7", "output_token_count": 200},
        ]
        assert accuracy_under_budget(preds, 300, "math") == 1.0

    def test_partial_budget(self):
        preds = [
            {"predicted_answer": "42", "ground_truth": "42", "output_token_count": 100},
            {"predicted_answer": "7", "ground_truth": "7", "output_token_count": 500},
        ]
        # Only first is within budget (100 <= 200), accuracy = 1/1 within budget
        assert accuracy_under_budget(preds, 200, "math") == 1.0


class TestCalibration:
    def test_ece_perfect(self):
        """Perfectly calibrated: confidence matches accuracy."""
        confidences = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1])
        accuracies = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        ece = expected_calibration_error(confidences, accuracies, num_bins=5)
        assert ece < 0.15  # Should be close to 0

    def test_brier_perfect(self):
        confidences = np.array([1.0, 1.0, 0.0, 0.0])
        accuracies = np.array([1.0, 1.0, 0.0, 0.0])
        assert brier_score(confidences, accuracies) == 0.0

    def test_brier_worst(self):
        confidences = np.array([1.0, 1.0, 1.0])
        accuracies = np.array([0.0, 0.0, 0.0])
        assert brier_score(confidences, accuracies) == 1.0
