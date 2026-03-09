"""Configuration utilities using OmegaConf."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """Load YAML config with optional CLI overrides.

    Args:
        config_path: Path to base YAML config.
        overrides: List of dotpath=value override strings (e.g. ["train.lr=1e-4"]).

    Returns:
        Merged DictConfig.
    """
    base = OmegaConf.load(str(config_path))
    if overrides:
        cli = OmegaConf.from_dotlist(overrides)
        base = OmegaConf.merge(base, cli)
    OmegaConf.resolve(base)
    return base


def load_config_with_defaults(*config_paths: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """Load and merge multiple config files (later ones override earlier)."""
    configs = [OmegaConf.load(str(p)) for p in config_paths if Path(p).exists()]
    if not configs:
        raise FileNotFoundError(f"No config files found: {config_paths}")
    merged = configs[0]
    for c in configs[1:]:
        merged = OmegaConf.merge(merged, c)
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(merged)
    return merged


def parse_args_with_config() -> DictConfig:
    """Parse command-line arguments: --config path [overrides...]."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("overrides", nargs="*", help="Override config values as key=value")
    args = parser.parse_args()
    return load_config(args.config, args.overrides)


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """Save resolved config to YAML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))


def config_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Convert config to plain dict."""
    return OmegaConf.to_container(cfg, resolve=True)
