"""SFT training entry point."""
from __future__ import annotations

from src.training.sft_trainer import SFTTrainer
from src.utils.config import parse_args_with_config
from src.utils.dist import setup_distributed
from src.utils.seed import set_seed


def main():
    setup_distributed()
    cfg = parse_args_with_config()
    set_seed(cfg.train.get("seed", 42))
    trainer = SFTTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
