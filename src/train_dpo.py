"""DPO training entry point."""
from __future__ import annotations

from src.training.dpo_trainer import DPOTrainer
from src.utils.config import parse_args_with_config
from src.utils.dist import setup_distributed
from src.utils.seed import set_seed


def main():
    setup_distributed()
    cfg = parse_args_with_config()
    set_seed(cfg.train.get("seed", 42))
    trainer = DPOTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
