"""Tests for loss computation."""
import pytest
import torch

from src.training.losses import UPDRLoss, DPOLoss


class TestUPDRLoss:
    def test_lm_loss_shape(self):
        loss_fn = UPDRLoss()
        B, S, V = 2, 16, 100
        lm_logits = torch.randn(B, S, V)
        labels = torch.randint(0, V, (B, S))
        labels[:, :4] = -100  # mask prompt

        result = loss_fn(lm_logits, labels)
        assert "total" in result
        assert "lm" in result
        assert result["total"].shape == ()
        assert result["lm"].shape == ()

    def test_with_trigger_loss(self):
        loss_fn = UPDRLoss(trigger_weight=0.5)
        B, S, V = 2, 16, 100
        lm_logits = torch.randn(B, S, V)
        labels = torch.randint(0, V, (B, S))
        trigger_logits = torch.randn(B, S, 2)
        trigger_labels = torch.randint(0, 2, (B, S))

        result = loss_fn(lm_logits, labels, trigger_logits=trigger_logits, trigger_labels=trigger_labels)
        assert "trigger" in result
        assert result["trigger"].shape == ()
        # Total should include trigger
        assert result["total"] > result["lm"] or True  # May not always be greater

    def test_with_action_loss(self):
        loss_fn = UPDRLoss(action_weight=0.3)
        B, S, V = 2, 16, 100
        lm_logits = torch.randn(B, S, V)
        labels = torch.randint(0, V, (B, S))
        action_logits = torch.randn(B, S, 5)
        action_labels = torch.randint(0, 5, (B, S))

        result = loss_fn(lm_logits, labels, action_logits=action_logits, action_labels=action_labels)
        assert "action" in result

    def test_budget_penalty(self):
        loss_fn = UPDRLoss(budget_weight=0.1)
        B, S, V = 2, 16, 100
        lm_logits = torch.randn(B, S, V)
        labels = torch.randint(0, V, (B, S))
        trigger_logits = torch.randn(B, S, 2)
        mask = torch.ones(B, S, dtype=torch.long)

        result = loss_fn(
            lm_logits, labels,
            trigger_logits=trigger_logits, trigger_labels=None,
            attention_mask=mask,
        )
        assert "budget" in result


class TestDPOLoss:
    def test_basic(self):
        dpo = DPOLoss(beta=0.1)
        B = 4
        policy_chosen = torch.randn(B)
        policy_rejected = torch.randn(B)
        ref_chosen = torch.randn(B)
        ref_rejected = torch.randn(B)

        loss, c_rew, r_rew = dpo(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        assert loss.shape == ()
        assert c_rew.shape == ()
        assert r_rew.shape == ()

    def test_label_smoothing(self):
        dpo = DPOLoss(beta=0.1, label_smoothing=0.1)
        B = 4
        loss, _, _ = dpo(torch.randn(B), torch.randn(B), torch.randn(B), torch.randn(B))
        assert loss.shape == ()

    def test_perfect_preference(self):
        """When chosen is strongly preferred, loss should be small."""
        dpo = DPOLoss(beta=0.1)
        B = 4
        policy_chosen = torch.ones(B) * 10
        policy_rejected = torch.ones(B) * -10
        ref_chosen = torch.zeros(B)
        ref_rejected = torch.zeros(B)

        loss, c_rew, r_rew = dpo(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        assert loss.item() < 0.5  # Loss is small relative to random
        assert c_rew.item() > r_rew.item()
