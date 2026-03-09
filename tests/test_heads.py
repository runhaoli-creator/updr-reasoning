"""Tests for trigger and action head shapes."""
import pytest
import torch

from src.models.trigger_head import TriggerHead
from src.models.action_head import ActionHead


class TestTriggerHead:
    def test_output_shape(self):
        head = TriggerHead(hidden_size=256)
        x = torch.randn(2, 10, 256)
        out = head(x)
        assert out.shape == (2, 10, 2)

    def test_predict_shape(self):
        head = TriggerHead(hidden_size=256)
        x = torch.randn(2, 10, 256)
        probs = head.predict(x)
        assert probs.shape == (2, 10)
        assert (probs >= 0).all()
        assert (probs <= 1).all()

    def test_forward_casts_input_dtype(self):
        head = TriggerHead(hidden_size=256)
        x = torch.randn(2, 10, 256, dtype=torch.float64)
        out = head(x)
        assert out.shape == (2, 10, 2)
        assert out.dtype == next(head.parameters()).dtype


class TestActionHead:
    def test_output_shape(self):
        head = ActionHead(hidden_size=256, num_labels=5)
        x = torch.randn(2, 10, 256)
        out = head(x)
        assert out.shape == (2, 10, 5)

    def test_predict_shape(self):
        head = ActionHead(hidden_size=256, num_labels=5)
        x = torch.randn(2, 10, 256)
        pred = head.predict(x)
        assert pred.shape == (2, 10)
        assert (pred >= 0).all()
        assert (pred < 5).all()

    def test_custom_num_labels(self):
        head = ActionHead(hidden_size=128, num_labels=3)
        x = torch.randn(1, 5, 128)
        out = head(x)
        assert out.shape == (1, 5, 3)

    def test_forward_casts_input_dtype(self):
        head = ActionHead(hidden_size=256, num_labels=5)
        x = torch.randn(2, 10, 256, dtype=torch.float64)
        out = head(x)
        assert out.shape == (2, 10, 5)
        assert out.dtype == next(head.parameters()).dtype
