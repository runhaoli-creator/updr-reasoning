"""Action head: predicts next reasoning action at each position."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.special_tokens import NUM_ACTION_LABELS


class ActionHead(nn.Module):
    """Multi-class classification head for reasoning actions.

    Predicts one of: continue, critique, verify, repair, finalize.
    """

    def __init__(self, hidden_size: int, num_labels: int = NUM_ACTION_LABELS, dropout: float = 0.1):
        super().__init__()
        self.num_labels = num_labels
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, num_labels),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
        Returns:
            logits: (batch, seq_len, num_labels)
        """
        first_param = next(self.parameters())
        if hidden_states.device != first_param.device or hidden_states.dtype != first_param.dtype:
            hidden_states = hidden_states.to(device=first_param.device, dtype=first_param.dtype)
        return self.head(hidden_states)

    def predict(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return predicted action indices."""
        logits = self.forward(hidden_states)
        return logits.argmax(dim=-1)
