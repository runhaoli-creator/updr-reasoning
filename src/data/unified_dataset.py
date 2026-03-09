"""Unified dataset class for UPDR training and evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from src.data.prompting import build_prompt, build_training_target
from src.models.special_tokens import (
    ACTION_LABEL_TO_ID,
    TRIGGER_CONTINUE,
    TRIGGER_UNCERTAIN,
    get_updr_token_ids,
)
from src.utils.io import read_jsonl


class UPDRDataset(Dataset):
    """Unified dataset for UPDR training across all benchmarks.

    Loads processed JSONL records and tokenizes them for training with:
      - LM labels
      - Trigger labels (optional)
      - Action labels (optional)
    """

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 2048,
        mode: str = "updr",  # "updr", "cot", "answer_only"
        prompt_mode: str = "updr_train",  # prompt template mode
        include_trigger_labels: bool = True,
        include_action_labels: bool = True,
    ):
        self.records = read_jsonl(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode
        self.prompt_mode = prompt_mode
        self.include_trigger_labels = include_trigger_labels
        self.include_action_labels = include_action_labels

        self.updr_ids = get_updr_token_ids(tokenizer)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]

        # Build prompt + target
        prompt = build_prompt(
            question=record["question"],
            mode=self.prompt_mode,
            choices=record.get("choices"),
            dataset_name=record.get("dataset_name", ""),
        )
        target = build_training_target(record, mode=self.mode)

        full_text = prompt + target + self.tokenizer.eos_token

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        # LM labels: mask prompt tokens with -100
        prompt_encoding = self.tokenizer(prompt, return_tensors=None)
        prompt_len = len(prompt_encoding["input_ids"])
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        # ── Build trigger labels ──────────────────────────────────────
        trigger_labels = None
        if self.include_trigger_labels:
            trigger_labels = self._build_trigger_labels(input_ids, record)

        # ── Build action labels ───────────────────────────────────────
        action_labels = None
        if self.include_action_labels:
            action_labels = self._build_action_labels(input_ids)

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if trigger_labels is not None:
            result["trigger_labels"] = trigger_labels
        if action_labels is not None:
            result["action_labels"] = action_labels

        return result

    def _build_trigger_labels(self, input_ids: list[int], record: dict) -> list[int]:
        """Build per-token binary trigger labels.

        Label positions just before <uncertain> as TRIGGER_UNCERTAIN,
        all other positions as TRIGGER_CONTINUE. Prompt positions are -100.

        Always derives labels from token IDs in the tokenized sequence.
        """
        labels = [-100] * len(input_ids)
        uncertain_id = self.updr_ids.get("<uncertain>")

        # Always derive from token IDs — the precomputed trigger_labels field
        # is just metadata (e.g., [1] = "has uncertainty") not per-token labels.
        for i, tid in enumerate(input_ids):
            if tid == uncertain_id and i > 0:
                # The position before <uncertain> should predict trigger
                labels[i - 1] = TRIGGER_UNCERTAIN

        # Set non-prompt, non-trigger positions to continue
        prompt_end = self._find_prompt_end(input_ids)
        for i in range(prompt_end, len(input_ids)):
            if labels[i] == -100:
                labels[i] = TRIGGER_CONTINUE

        return labels

    def _build_action_labels(self, input_ids: list[int]) -> list[int]:
        """Build per-token action labels based on special token positions."""
        labels = [-100] * len(input_ids)
        prompt_end = self._find_prompt_end(input_ids)

        # Map special token IDs to action labels
        token_to_action = {
            self.updr_ids["<critic>"]: ACTION_LABEL_TO_ID["critique"],
            self.updr_ids["<verify>"]: ACTION_LABEL_TO_ID["verify"],
            self.updr_ids["<repair>"]: ACTION_LABEL_TO_ID["repair"],
            self.updr_ids["<final>"]: ACTION_LABEL_TO_ID["finalize"],
        }

        for i in range(prompt_end, len(input_ids)):
            tid = input_ids[i]
            if tid in token_to_action:
                # Position before action token should predict that action
                if i > 0:
                    labels[i - 1] = token_to_action[tid]

        # Non-prompt, non-action positions get "continue"
        for i in range(prompt_end, len(input_ids)):
            if labels[i] == -100:
                labels[i] = ACTION_LABEL_TO_ID["continue"]

        return labels

    def _find_prompt_end(self, input_ids: list[int]) -> int:
        """Find the end of the prompt (start of generation target).

        For UPDR modes: position of <draft> token.
        For other modes: use a heuristic based on prompt length stored during tokenization.
        Returns 0 only as a last resort, but labels at position 0 are masked by the
        caller via the prompt-length masking in __getitem__.
        """
        draft_id = self.updr_ids.get("<draft>")
        if draft_id is not None:
            try:
                return input_ids.index(draft_id)
            except ValueError:
                pass
        # For non-UPDR modes, return len(input_ids) so no auxiliary labels
        # are generated (all stay -100) — these baselines don't use aux heads.
        if self.mode in ("answer_only", "cot"):
            return len(input_ids)
        return 0


class UPDREvalDataset(Dataset):
    """Lightweight dataset for evaluation — returns raw records for generation."""

    def __init__(self, data_path: str | Path):
        self.records = read_jsonl(data_path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]
