"""Tests for config loading."""
import tempfile
import pytest

from src.utils.config import load_config, save_config


class TestConfig:
    def test_load_and_override(self):
        import yaml

        cfg_data = {
            "model": {"name": "test_model", "hidden_size": 256},
            "train": {"lr": 1e-4, "epochs": 3},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg_data, f)
            path = f.name

        cfg = load_config(path)
        assert cfg.model.name == "test_model"
        assert cfg.train.lr == 1e-4

        # Test override
        cfg = load_config(path, overrides=["train.lr=2e-5"])
        assert cfg.train.lr == 2e-5

    def test_save_config(self):
        import yaml
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"a": 1, "b": {"c": 2}})
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            path = f.name

        save_config(cfg, path)
        loaded = load_config(path)
        assert loaded.a == 1
        assert loaded.b.c == 2
