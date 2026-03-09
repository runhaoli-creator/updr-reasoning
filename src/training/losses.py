"""Loss functions for UPDR training."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UPDRLoss(nn.Module):
    """Combined loss for UPDR training: LM + trigger + action + budget.

    This module computes losses from pre-computed logits (not the model forward).
    Use it if you need custom loss composition outside of UPDRModel.forward().
    """

    def __init__(
        self,
        trigger_weight: float = 0.5,
        action_weight: float = 0.3,
        budget_weight: float = 0.0,
        budget_penalty_type: str = "length",  # "length" or "trigger_count"
    ):
        super().__init__()
        self.trigger_weight = trigger_weight
        self.action_weight = action_weight
        self.budget_weight = budget_weight
        self.budget_penalty_type = budget_penalty_type

        self.lm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self.trigger_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self.action_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        lm_logits: torch.Tensor,
        labels: torch.Tensor,
        trigger_logits: torch.Tensor | None = None,
        trigger_labels: torch.Tensor | None = None,
        action_logits: torch.Tensor | None = None,
        action_labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute all losses.

        Returns:
            Dict with 'total', 'lm', 'trigger', 'action', 'budget' loss values.
        """
        losses = {}

        # LM loss
        shift_logits = lm_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        lm_loss = self.lm_criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        losses["lm"] = lm_loss

        total = lm_loss

        # Trigger loss
        if trigger_logits is not None and trigger_labels is not None:
            t_loss = self.trigger_criterion(
                trigger_logits.view(-1, 2),
                trigger_labels.view(-1),
            )
            losses["trigger"] = t_loss
            total = total + self.trigger_weight * t_loss

        # Action loss
        if action_logits is not None and action_labels is not None:
            num_actions = action_logits.size(-1)
            a_loss = self.action_criterion(
                action_logits.view(-1, num_actions),
                action_labels.view(-1),
            )
            losses["action"] = a_loss
            total = total + self.action_weight * a_loss

        # Budget penalty
        if self.budget_weight > 0 and trigger_logits is not None:
            budget_loss = self._compute_budget_penalty(trigger_logits, attention_mask)
            losses["budget"] = budget_loss
            total = total + self.budget_weight * budget_loss

        losses["total"] = total
        return losses

    def _compute_budget_penalty(
        self,
        trigger_logits: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Penalize excessive trigger predictions to encourage efficiency."""
        # Probability of triggering (class 1)
        trigger_probs = F.softmax(trigger_logits, dim=-1)[..., 1]  # (B, S)

        if attention_mask is not None:
            trigger_probs = trigger_probs * attention_mask.float()
            # Average trigger probability across non-masked tokens
            penalty = trigger_probs.sum(dim=-1) / attention_mask.sum(dim=-1).clamp(min=1)
        else:
            penalty = trigger_probs.mean(dim=-1)

        return penalty.mean()


class DPOLoss(nn.Module):
    """Direct Preference Optimization loss.

    L_DPO = -log σ(β * (log π(y_w|x) - log π(y_l|x) - log π_ref(y_w|x) + log π_ref(y_l|x)))
    """

    def __init__(self, beta: float = 0.1, label_smoothing: float = 0.0):
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute DPO loss.

        Args:
            policy_chosen_logps: Log probs of chosen sequences under policy.
            policy_rejected_logps: Log probs of rejected sequences under policy.
            reference_chosen_logps: Log probs of chosen sequences under reference.
            reference_rejected_logps: Log probs of rejected sequences under reference.

        Returns:
            (loss, chosen_rewards, rejected_rewards)
        """
        chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps)
        rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps)

        logits = chosen_rewards - rejected_rewards

        if self.label_smoothing > 0:
            loss = (
                -F.logsigmoid(logits) * (1 - self.label_smoothing)
                - F.logsigmoid(-logits) * self.label_smoothing
            )
        else:
            loss = -F.logsigmoid(logits)

        return loss.mean(), chosen_rewards.detach().mean(), rejected_rewards.detach().mean()
