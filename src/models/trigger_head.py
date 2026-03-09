"""Trigger head: predicts whether to emit <uncertain> at each position."""
from __future__ import annotations

import torch
import torch.nn as nn


class TriggerHead(nn.Module):
    """Binary classification head over hidden states.

    Predicts whether the model should continue normal generation (0)
    or emit an uncertainty trigger (1) at each token position.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 2),  # binary: continue vs trigger
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
        Returns:
            logits: (batch, seq_len, 2)
        """
        first_param = next(self.parameters())
        if hidden_states.device != first_param.device or hidden_states.dtype != first_param.dtype:
            hidden_states = hidden_states.to(device=first_param.device, dtype=first_param.dtype)
        return self.head(hidden_states)

    def predict(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return trigger probabilities (probability of class 1)."""
        logits = self.forward(hidden_states)
        return torch.softmax(logits, dim=-1)[..., 1]
