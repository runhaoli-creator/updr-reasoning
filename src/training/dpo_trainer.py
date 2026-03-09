"""DPO Trainer for UPDR preference optimization."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.updr_model import UPDRModel
from src.training.losses import DPOLoss
from src.utils.dist import barrier, get_rank, get_world_size, is_main_process
from src.utils.io import ensure_dir, read_jsonl, write_json
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


class DPOPairDataset(Dataset):
    """Dataset of preference pairs for DPO training.

    Each record should have:
      - prompt: str
      - chosen: str (preferred completion)
      - rejected: str (dis-preferred completion)
    """

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048):
        self.records = read_jsonl(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        prompt = record["prompt"]
        chosen = record["chosen"]
        rejected = record["rejected"]

        # Tokenize chosen
        chosen_text = prompt + chosen + self.tokenizer.eos_token
        chosen_enc = self.tokenizer(
            chosen_text, max_length=self.max_length, truncation=True, return_tensors=None
        )

        # Tokenize rejected
        rejected_text = prompt + rejected + self.tokenizer.eos_token
        rejected_enc = self.tokenizer(
            rejected_text, max_length=self.max_length, truncation=True, return_tensors=None
        )

        # Prompt length for masking
        prompt_enc = self.tokenizer(prompt, return_tensors=None)
        prompt_len = len(prompt_enc["input_ids"])

        return {
            "chosen_input_ids": chosen_enc["input_ids"],
            "chosen_attention_mask": chosen_enc["attention_mask"],
            "chosen_labels": [-100] * prompt_len + chosen_enc["input_ids"][prompt_len:],
            "rejected_input_ids": rejected_enc["input_ids"],
            "rejected_attention_mask": rejected_enc["attention_mask"],
            "rejected_labels": [-100] * prompt_len + rejected_enc["input_ids"][prompt_len:],
        }


class DPOCollator:
    """Collator for DPO pairs — pads chosen and rejected separately."""

    def __init__(self, tokenizer, max_length: int = 2048):
        self.pad_id = tokenizer.pad_token_id or 0
        self.max_length = max_length

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = {}
        for prefix in ("chosen", "rejected"):
            ids_key = f"{prefix}_input_ids"
            mask_key = f"{prefix}_attention_mask"
            label_key = f"{prefix}_labels"

            max_len = min(max(len(f[ids_key]) for f in features), self.max_length)
            max_len = ((max_len + 7) // 8) * 8

            padded_ids, padded_mask, padded_labels = [], [], []
            for f in features:
                length = len(f[ids_key])
                pad = max_len - length
                padded_ids.append([self.pad_id] * pad + f[ids_key][:max_len])
                padded_mask.append([0] * pad + f[mask_key][:max_len])
                padded_labels.append([-100] * pad + f[label_key][:max_len])

            batch[ids_key] = torch.tensor(padded_ids, dtype=torch.long)
            batch[mask_key] = torch.tensor(padded_mask, dtype=torch.long)
            batch[label_key] = torch.tensor(padded_labels, dtype=torch.long)

        return batch


def compute_logps(model: UPDRModel, input_ids, attention_mask, labels):
    """Compute per-sequence log probabilities under the model."""
    with torch.no_grad() if not model.training else torch.enable_grad():
        outputs = model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    logits = outputs.logits

    # Shift for causal LM
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(
        log_probs, dim=-1, index=shift_labels.unsqueeze(-1).clamp(min=0)
    ).squeeze(-1)

    # Mask out padding / prompt tokens
    mask = (shift_labels != -100).float()
    seq_logps = (per_token_logps * mask).sum(dim=-1)

    return seq_logps


class DPOTrainer:
    """DPO trainer for UPDR preference optimization."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.output_dir = Path(cfg.train.output_dir)
        ensure_dir(self.output_dir)
        set_seed(cfg.train.get("seed", 42))

    def train(self) -> None:
        cfg = self.cfg

        # Load policy model
        logger.info(f"Loading policy model: {cfg.model.name_or_path}")
        policy = UPDRModel(
            model_name_or_path=cfg.model.name_or_path,
            use_trigger_head=False,
            use_action_head=False,
            torch_dtype=cfg.model.get("torch_dtype", "bfloat16"),
        )

        # Load reference model (frozen)
        ref_path = cfg.train.get("reference_model_path", cfg.model.name_or_path)
        logger.info(f"Loading reference model: {ref_path}")
        reference = UPDRModel(
            model_name_or_path=ref_path,
            use_trigger_head=False,
            use_action_head=False,
            torch_dtype=cfg.model.get("torch_dtype", "bfloat16"),
        )
        reference.eval()
        for p in reference.parameters():
            p.requires_grad = False

        # LoRA for policy if configured
        if cfg.train.get("use_lora", False):
            policy.prepare_for_lora(dict(cfg.get("lora", {})))

        device = torch.device(f"cuda:{get_rank()}" if torch.cuda.is_available() else "cpu")
        policy = policy.to(device)
        reference = reference.to(device)

        # Data
        dataset = DPOPairDataset(
            data_path=cfg.data.train_path,
            tokenizer=policy.tokenizer,
            max_length=cfg.data.get("max_length", 2048),
        )
        collator = DPOCollator(policy.tokenizer, max_length=cfg.data.get("max_length", 2048))
        train_loader = DataLoader(
            dataset,
            batch_size=cfg.train.per_device_batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=cfg.data.get("num_workers", 4),
            pin_memory=True,
        )

        # Optimizer
        optimizer = AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=cfg.train.learning_rate,
            weight_decay=cfg.train.get("weight_decay", 0.01),
        )

        dpo_loss_fn = DPOLoss(
            beta=cfg.train.get("dpo_beta", 0.1),
            label_smoothing=cfg.train.get("dpo_label_smoothing", 0.0),
        )

        num_epochs = cfg.train.num_epochs
        use_amp = cfg.train.get("mixed_precision", "bf16") != "no"
        amp_dtype = torch.bfloat16

        logger.info(f"Starting DPO training: {num_epochs} epochs")

        for epoch in range(num_epochs):
            policy.train()
            epoch_loss = 0.0

            pbar = tqdm(train_loader, desc=f"DPO Epoch {epoch+1}", disable=not is_main_process())

            for batch in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    # Policy log probs
                    policy_chosen_logps = compute_logps(
                        policy, batch["chosen_input_ids"],
                        batch["chosen_attention_mask"], batch["chosen_labels"]
                    )
                    policy_rejected_logps = compute_logps(
                        policy, batch["rejected_input_ids"],
                        batch["rejected_attention_mask"], batch["rejected_labels"]
                    )

                    # Reference log probs
                    with torch.no_grad():
                        ref_chosen_logps = compute_logps(
                            reference, batch["chosen_input_ids"],
                            batch["chosen_attention_mask"], batch["chosen_labels"]
                        )
                        ref_rejected_logps = compute_logps(
                            reference, batch["rejected_input_ids"],
                            batch["rejected_attention_mask"], batch["rejected_labels"]
                        )

                    loss, chosen_rewards, rejected_rewards = dpo_loss_fn(
                        policy_chosen_logps, policy_rejected_logps,
                        ref_chosen_logps, ref_rejected_logps,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.get("max_grad_norm", 1.0))
                optimizer.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "c_rew": f"{chosen_rewards.item():.3f}",
                    "r_rew": f"{rejected_rewards.item():.3f}",
                })

            avg_loss = epoch_loss / len(train_loader)
            logger.info(f"DPO Epoch {epoch+1}: loss={avg_loss:.4f}")

            if is_main_process():
                save_dir = str(self.output_dir / f"dpo-epoch{epoch+1}")
                policy.save_pretrained(save_dir)

        if is_main_process():
            policy.save_pretrained(str(self.output_dir / "dpo-final"))
            logger.info("DPO training complete.")
