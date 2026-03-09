"""Data collators for UPDR training."""
from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedTokenizer


class UPDRCollator:
    """Collator that pads input_ids, labels, trigger_labels, action_labels."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 2048,
        pad_to_multiple_of: int | None = 8,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.pad_token_id = tokenizer.pad_token_id or 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        # Find max length in batch
        max_len = min(
            max(len(f["input_ids"]) for f in features),
            self.max_length,
        )
        if self.pad_to_multiple_of:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
        }
        has_trigger = "trigger_labels" in features[0]
        has_action = "action_labels" in features[0]
        if has_trigger:
            batch["trigger_labels"] = []
        if has_action:
            batch["action_labels"] = []

        for f in features:
            length = len(f["input_ids"])
            pad_len = max_len - length

            # Left-pad input_ids and attention_mask (for causal LM)
            batch["input_ids"].append([self.pad_token_id] * pad_len + f["input_ids"][:max_len])
            batch["attention_mask"].append([0] * pad_len + f["attention_mask"][:max_len])
            batch["labels"].append([-100] * pad_len + f["labels"][:max_len])

            if has_trigger:
                batch["trigger_labels"].append([-100] * pad_len + f["trigger_labels"][:max_len])
            if has_action:
                batch["action_labels"].append([-100] * pad_len + f["action_labels"][:max_len])

        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}
