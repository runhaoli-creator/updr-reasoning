"""UPDR Model: Causal LM + Trigger Head + Action Head."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from src.models.action_head import ActionHead
from src.models.special_tokens import add_special_tokens
from src.models.trigger_head import TriggerHead


@dataclass
class UPDRModelOutput:
    """Output container for the UPDR model forward pass."""

    lm_logits: torch.Tensor                      # (B, S, V)
    trigger_logits: Optional[torch.Tensor] = None  # (B, S, 2)
    action_logits: Optional[torch.Tensor] = None   # (B, S, num_actions)
    hidden_states: Optional[torch.Tensor] = None   # (B, S, H)
    loss: Optional[torch.Tensor] = None
    lm_loss: Optional[torch.Tensor] = None
    trigger_loss: Optional[torch.Tensor] = None
    action_loss: Optional[torch.Tensor] = None


class UPDRModel(nn.Module):
    """Wrapped causal LM with UPDR trigger and action heads.

    Supports:
      - Standard causal LM forward/generation (baseline modes)
      - Trigger head for uncertainty prediction
      - Action head for reasoning-action prediction
      - Joint training with configurable auxiliary loss weights
    """

    def __init__(
        self,
        model_name_or_path: str,
        use_trigger_head: bool = True,
        use_action_head: bool = True,
        trigger_loss_weight: float = 0.5,
        action_loss_weight: float = 0.3,
        head_dropout: float = 0.1,
        torch_dtype: torch.dtype | str = "auto",
        attn_implementation: str | None = None,
        trust_remote_code: bool = True,
        use_flash_attention: bool = False,
    ):
        super().__init__()

        self.use_trigger_head = use_trigger_head
        self.use_action_head = use_action_head
        self.trigger_loss_weight = trigger_loss_weight
        self.action_loss_weight = action_loss_weight

        # ── Load tokenizer ────────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Add UPDR special tokens
        num_added = add_special_tokens(self.tokenizer)

        # ── Load base causal LM ──────────────────────────────────────────
        model_kwargs = dict(
            trust_remote_code=trust_remote_code,
        )
        if torch_dtype != "auto":
            dtype_val = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
            model_kwargs["dtype"] = dtype_val
        else:
            model_kwargs["dtype"] = "auto"

        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        elif use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.base_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **model_kwargs
        )

        # Resize embeddings if new tokens were added
        if num_added > 0:
            self.base_model.resize_token_embeddings(len(self.tokenizer))

        hidden_size = self.base_model.config.hidden_size

        # ── Auxiliary heads ───────────────────────────────────────────────
        self.trigger_head = TriggerHead(hidden_size, dropout=head_dropout) if use_trigger_head else None
        self.action_head = ActionHead(hidden_size, dropout=head_dropout) if use_action_head else None
        self._align_auxiliary_heads_with_base_model()

        # Loss functions for auxiliary heads
        self._trigger_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        self._action_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    def _align_auxiliary_heads_with_base_model(self) -> None:
        """Keep auxiliary heads on the same device/dtype as the base model."""
        try:
            base_param = next(self.base_model.parameters())
        except StopIteration:
            return

        if self.trigger_head is not None:
            self.trigger_head = self.trigger_head.to(device=base_param.device, dtype=base_param.dtype)
        if self.action_head is not None:
            self.action_head = self.action_head.to(device=base_param.device, dtype=base_param.dtype)

    @property
    def device(self) -> torch.device:
        return next(self.base_model.parameters()).device

    @property
    def config(self):
        return self.base_model.config

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        trigger_labels: Optional[torch.Tensor] = None,
        action_labels: Optional[torch.Tensor] = None,
        return_hidden_states: bool = False,
    ) -> UPDRModelOutput:
        """Forward pass with optional auxiliary head losses.

        Args:
            input_ids: (B, S) token IDs.
            attention_mask: (B, S) attention mask.
            labels: (B, S) LM labels (-100 for masked positions).
            trigger_labels: (B, S) binary trigger labels (-100 for masked).
            action_labels: (B, S) action class labels (-100 for masked).
            return_hidden_states: Whether to return hidden states.

        Returns:
            UPDRModelOutput with all logits and optional losses.
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
        )

        lm_logits = outputs.logits
        lm_loss = outputs.loss  # None if labels not provided

        # Get last hidden state for auxiliary heads
        hidden_states = outputs.hidden_states[-1]  # (B, S, H)

        # ── Trigger head ──────────────────────────────────────────────────
        trigger_logits = None
        trigger_loss = None
        if self.trigger_head is not None:
            trigger_logits = self.trigger_head(hidden_states)
            if trigger_labels is not None:
                trigger_loss = self._trigger_criterion(
                    trigger_logits.view(-1, 2),
                    trigger_labels.view(-1),
                )

        # ── Action head ───────────────────────────────────────────────────
        action_logits = None
        action_loss = None
        if self.action_head is not None:
            action_logits = self.action_head(hidden_states)
            if action_labels is not None:
                action_loss = self._action_criterion(
                    action_logits.view(-1, self.action_head.num_labels),
                    action_labels.view(-1),
                )

        # ── Combined loss ─────────────────────────────────────────────────
        total_loss = None
        if lm_loss is not None:
            total_loss = lm_loss
            if trigger_loss is not None:
                total_loss = total_loss + self.trigger_loss_weight * trigger_loss
            if action_loss is not None:
                total_loss = total_loss + self.action_loss_weight * action_loss

        return UPDRModelOutput(
            lm_logits=lm_logits,
            trigger_logits=trigger_logits,
            action_logits=action_logits,
            hidden_states=hidden_states if return_hidden_states else None,
            loss=total_loss,
            lm_loss=lm_loss,
            trigger_loss=trigger_loss,
            action_loss=action_loss,
        )

    def save_pretrained(self, save_dir: str) -> None:
        """Save model, tokenizer, and auxiliary heads."""
        import os

        self.base_model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        if self.trigger_head is not None:
            torch.save(self.trigger_head.state_dict(), os.path.join(save_dir, "trigger_head.pt"))
        if self.action_head is not None:
            torch.save(self.action_head.state_dict(), os.path.join(save_dir, "action_head.pt"))

    @classmethod
    def from_pretrained(cls, save_dir: str, **kwargs) -> "UPDRModel":
        """Load a previously saved UPDR model."""
        import os
        import json

        adapter_config_path = os.path.join(save_dir, "adapter_config.json")
        model_name_or_path = save_dir
        if os.path.exists(adapter_config_path):
            with open(adapter_config_path) as f:
                adapter_config = json.load(f)
            model_name_or_path = adapter_config.get("base_model_name_or_path", save_dir)

        model = cls(model_name_or_path=model_name_or_path, **kwargs)
        if os.path.exists(adapter_config_path):
            from peft import PeftModel

            model.tokenizer = AutoTokenizer.from_pretrained(
                save_dir,
                trust_remote_code=kwargs.get("trust_remote_code", True),
                padding_side="left",
            )
            if model.tokenizer.pad_token is None:
                model.tokenizer.pad_token = model.tokenizer.eos_token
            model.base_model.resize_token_embeddings(len(model.tokenizer))
            model.base_model = PeftModel.from_pretrained(model.base_model, save_dir)

        base_param = next(model.base_model.parameters())
        trigger_path = os.path.join(save_dir, "trigger_head.pt")
        if model.trigger_head is not None and os.path.exists(trigger_path):
            model.trigger_head.load_state_dict(torch.load(trigger_path, map_location="cpu"))
            model.trigger_head = model.trigger_head.to(device=base_param.device, dtype=base_param.dtype)

        action_path = os.path.join(save_dir, "action_head.pt")
        if model.action_head is not None and os.path.exists(action_path):
            model.action_head.load_state_dict(torch.load(action_path, map_location="cpu"))
            model.action_head = model.action_head.to(device=base_param.device, dtype=base_param.dtype)

        model._align_auxiliary_heads_with_base_model()

        return model

    def prepare_for_lora(self, lora_config: dict) -> "UPDRModel":
        """Apply LoRA to the base model using PEFT.

        Args:
            lora_config: Dict with LoRA parameters (r, lora_alpha, target_modules, etc.)
        """
        from peft import LoraConfig, get_peft_model, TaskType

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_config.get("r", 16),
            lora_alpha=lora_config.get("lora_alpha", 32),
            lora_dropout=lora_config.get("lora_dropout", 0.05),
            target_modules=lora_config.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            bias=lora_config.get("bias", "none"),
        )
        self.base_model = get_peft_model(self.base_model, peft_config)
        self._align_auxiliary_heads_with_base_model()
        self.base_model.print_trainable_parameters()
        return self

    def gradient_checkpointing_enable(self) -> None:
        self.base_model.gradient_checkpointing_enable()

    def get_nb_trainable_parameters(self) -> tuple[int, int]:
        """Return (trainable_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total
