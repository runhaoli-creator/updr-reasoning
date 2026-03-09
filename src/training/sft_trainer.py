"""SFT Trainer for UPDR structured reasoning."""
from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from src.data.collators import UPDRCollator
from src.data.unified_dataset import UPDRDataset
from src.models.updr_model import UPDRModel
from src.utils.dist import (
    barrier,
    get_rank,
    get_world_size,
    is_main_process,
    setup_distributed,
)
from src.utils.io import ensure_dir, write_json
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


class SFTTrainer:
    """Supervised fine-tuning trainer for UPDR.

    Supports:
      - Full finetune and LoRA modes
      - Trigger + action auxiliary head training
      - Gradient accumulation, mixed precision, gradient checkpointing
      - Multi-GPU via Accelerate or manual DDP
      - WandB logging
    """

    def __init__(self, cfg):
        """
        Args:
            cfg: OmegaConf DictConfig with train, model, data, etc. sections.
        """
        self.cfg = cfg
        self.output_dir = Path(cfg.train.output_dir)
        ensure_dir(self.output_dir)

        set_seed(cfg.train.get("seed", 42))

    def train(self) -> None:
        """Main training loop."""
        cfg = self.cfg

        # ── Setup model ───────────────────────────────────────────────
        logger.info(f"Loading model: {cfg.model.name_or_path}")
        model = UPDRModel(
            model_name_or_path=cfg.model.name_or_path,
            use_trigger_head=cfg.model.get("use_trigger_head", True),
            use_action_head=cfg.model.get("use_action_head", True),
            trigger_loss_weight=cfg.train.get("trigger_loss_weight", 0.5),
            action_loss_weight=cfg.train.get("action_loss_weight", 0.3),
            head_dropout=cfg.model.get("head_dropout", 0.1),
            torch_dtype=cfg.model.get("torch_dtype", "bfloat16"),
            use_flash_attention=cfg.model.get("use_flash_attention", False),
        )

        # LoRA if configured
        if cfg.train.get("use_lora", False):
            lora_cfg = cfg.get("lora", {})
            model.prepare_for_lora(dict(lora_cfg))

        # Gradient checkpointing
        if cfg.train.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()

        trainable, total = model.get_nb_trainable_parameters()
        logger.info(f"Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.2f}%)")

        # ── Setup data ────────────────────────────────────────────────
        train_dataset = UPDRDataset(
            data_path=cfg.data.train_path,
            tokenizer=model.tokenizer,
            max_length=cfg.data.get("max_length", 2048),
            mode=cfg.data.get("training_mode", "updr"),
            prompt_mode=cfg.data.get("prompt_mode", "updr_train"),
            include_trigger_labels=cfg.model.get("use_trigger_head", True),
            include_action_labels=cfg.model.get("use_action_head", True),
        )

        collator = UPDRCollator(
            tokenizer=model.tokenizer,
            max_length=cfg.data.get("max_length", 2048),
        )

        # Sampler
        sampler = None
        if get_world_size() > 1:
            sampler = DistributedSampler(
                train_dataset, num_replicas=get_world_size(), rank=get_rank()
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.train.per_device_batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            collate_fn=collator,
            num_workers=cfg.data.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        # ── Device placement ──────────────────────────────────────────
        device = torch.device(f"cuda:{get_rank()}" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        if get_world_size() > 1:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[get_rank()], find_unused_parameters=True
            )

        raw_model = model.module if hasattr(model, "module") else model

        # ── Optimizer and scheduler ───────────────────────────────────
        optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.train.learning_rate,
            weight_decay=cfg.train.get("weight_decay", 0.01),
            betas=(cfg.train.get("adam_beta1", 0.9), cfg.train.get("adam_beta2", 0.999)),
        )

        num_epochs = cfg.train.num_epochs
        grad_accum = cfg.train.get("gradient_accumulation_steps", 1)
        total_steps = len(train_loader) * num_epochs // grad_accum
        warmup_steps = int(total_steps * cfg.train.get("warmup_ratio", 0.05))

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=cfg.train.get("min_lr", 1e-6)
        )

        # Mixed precision
        use_amp = cfg.train.get("mixed_precision", "bf16") != "no"
        amp_dtype = torch.bfloat16 if cfg.train.get("mixed_precision", "bf16") == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        # ── WandB ─────────────────────────────────────────────────────
        if is_main_process() and cfg.train.get("use_wandb", False):
            import wandb
            wandb.init(
                project=cfg.train.get("wandb_project", "updr"),
                name=cfg.train.get("run_name", "sft"),
                config=dict(cfg),
            )

        # ── Training loop ─────────────────────────────────────────────
        logger.info(f"Starting SFT training: {num_epochs} epochs, {total_steps} steps")
        global_step = 0
        best_loss = float("inf")

        for epoch in range(num_epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)

            model.train()
            epoch_loss = 0.0
            epoch_lm_loss = 0.0
            epoch_trigger_loss = 0.0
            epoch_action_loss = 0.0

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{num_epochs}",
                disable=not is_main_process(),
            )

            optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    output = raw_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                        trigger_labels=batch.get("trigger_labels"),
                        action_labels=batch.get("action_labels"),
                    )
                    loss = output.loss / grad_accum

                scaler.scale(loss).backward()

                if (step + 1) % grad_accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.get("max_grad_norm", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    global_step += 1

                # Logging
                epoch_loss += output.loss.item()
                if output.lm_loss is not None:
                    epoch_lm_loss += output.lm_loss.item()
                if output.trigger_loss is not None:
                    epoch_trigger_loss += output.trigger_loss.item()
                if output.action_loss is not None:
                    epoch_action_loss += output.action_loss.item()

                pbar.set_postfix({
                    "loss": f"{output.loss.item():.4f}",
                    "lm": f"{output.lm_loss.item() if output.lm_loss else 0:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                })

                if is_main_process() and cfg.train.get("use_wandb", False) and global_step % 10 == 0:
                    import wandb
                    log_dict = {
                        "train/loss": output.loss.item(),
                        "train/lm_loss": output.lm_loss.item() if output.lm_loss else 0,
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/epoch": epoch + step / len(train_loader),
                    }
                    if output.trigger_loss is not None:
                        log_dict["train/trigger_loss"] = output.trigger_loss.item()
                    if output.action_loss is not None:
                        log_dict["train/action_loss"] = output.action_loss.item()
                    wandb.log(log_dict, step=global_step)

            # Epoch summary
            n = len(train_loader)
            avg_loss = epoch_loss / n
            logger.info(
                f"Epoch {epoch+1}: loss={avg_loss:.4f} "
                f"lm={epoch_lm_loss/n:.4f} "
                f"trigger={epoch_trigger_loss/n:.4f} "
                f"action={epoch_action_loss/n:.4f}"
            )

            # Save checkpoint
            if is_main_process():
                save_dir = str(self.output_dir / f"checkpoint-epoch{epoch+1}")
                raw_model.save_pretrained(save_dir)
                logger.info(f"Saved checkpoint: {save_dir}")

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_dir = str(self.output_dir / "best")
                    raw_model.save_pretrained(best_dir)
                    logger.info(f"New best model saved: {best_dir}")

            barrier()

        # Save final
        if is_main_process():
            raw_model.save_pretrained(str(self.output_dir / "final"))
            write_json({"best_loss": best_loss, "total_steps": global_step}, str(self.output_dir / "train_summary.json"))
            logger.info("Training complete.")
