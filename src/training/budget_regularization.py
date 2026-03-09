"""Budget-aware regularization for UPDR Stage 3 training."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.special_tokens import get_updr_token_ids


class BudgetRegularizer(nn.Module):
    """Regularization terms to discourage unnecessary long repair traces.

    Supports:
      - Token-count penalty: penalize total tokens beyond a target budget
      - Trigger penalty: penalize unnecessary <uncertain> emissions
      - Intervention length penalty: penalize tokens in repair sections
    """

    def __init__(
        self,
        token_budget_target: int = 512,
        token_penalty_weight: float = 0.01,
        trigger_penalty_weight: float = 0.1,
        repair_length_penalty_weight: float = 0.005,
    ):
        super().__init__()
        self.token_budget_target = token_budget_target
        self.token_penalty_weight = token_penalty_weight
        self.trigger_penalty_weight = trigger_penalty_weight
        self.repair_length_penalty_weight = repair_length_penalty_weight

    def forward(
        self,
        trigger_logits: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        tokenizer=None,
        total_gen_length: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute budget regularization losses.

        Returns:
            Dict with named penalty terms and 'total'.
        """
        penalties = {}
        device = trigger_logits.device if trigger_logits is not None else torch.device("cpu")
        total = torch.tensor(0.0, device=device)

        # Trigger penalty: penalize high average trigger probability
        if trigger_logits is not None and self.trigger_penalty_weight > 0:
            trigger_probs = F.softmax(trigger_logits, dim=-1)[..., 1]
            if attention_mask is not None:
                mask = attention_mask.float()
                avg_trigger = (trigger_probs * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
            else:
                avg_trigger = trigger_probs.mean(dim=-1)
            trigger_pen = avg_trigger.mean()
            penalties["trigger_penalty"] = trigger_pen
            total = total + self.trigger_penalty_weight * trigger_pen

        # Token budget penalty: penalize sequences beyond target length
        if total_gen_length is not None and self.token_penalty_weight > 0:
            excess = F.relu(total_gen_length.float() - self.token_budget_target)
            budget_pen = (excess / self.token_budget_target).mean()
            penalties["token_budget_penalty"] = budget_pen
            total = total + self.token_penalty_weight * budget_pen

        # Repair section length penalty
        if input_ids is not None and tokenizer is not None and self.repair_length_penalty_weight > 0:
            updr_ids = get_updr_token_ids(tokenizer)
            repair_start_id = updr_ids.get("<repair>")
            repair_end_id = updr_ids.get("</repair>")

            batch_size = input_ids.size(0)
            repair_lengths = torch.zeros(batch_size, device=device)

            for b in range(batch_size):
                ids = input_ids[b].tolist()
                in_repair = False
                count = 0
                for tid in ids:
                    if tid == repair_start_id:
                        in_repair = True
                    elif tid == repair_end_id:
                        in_repair = False
                    elif in_repair:
                        count += 1
                repair_lengths[b] = count

            repair_pen = repair_lengths.mean() / self.token_budget_target
            penalties["repair_length_penalty"] = repair_pen
            total = total + self.repair_length_penalty_weight * repair_pen

        penalties["total"] = total
        return penalties


class BudgetAwareTrainer:
    """Stage 3 trainer: fine-tune with budget-aware regularization.

    This wraps an existing SFT training loop and adds budget penalties.
    In practice, use this after SFT and DPO for efficiency tuning.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.regularizer = BudgetRegularizer(
            token_budget_target=cfg.train.get("token_budget_target", 512),
            token_penalty_weight=cfg.train.get("token_penalty_weight", 0.01),
            trigger_penalty_weight=cfg.train.get("trigger_penalty_weight", 0.1),
            repair_length_penalty_weight=cfg.train.get("repair_length_penalty_weight", 0.005),
        )

    def compute_budget_loss(
        self,
        trigger_logits: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        input_ids: torch.Tensor | None = None,
        tokenizer=None,
    ) -> dict[str, torch.Tensor]:
        """Compute budget penalty to add to main training loss."""
        return self.regularizer(
            trigger_logits=trigger_logits,
            attention_mask=attention_mask,
            input_ids=input_ids,
            tokenizer=tokenizer,
        )
