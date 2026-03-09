"""Dataset registry: maps dataset names to loaders and evaluators."""
from __future__ import annotations

from typing import Callable, Optional


class DatasetRegistry:
    """Central registry for dataset loaders and evaluators."""

    _loaders: dict[str, Callable] = {}
    _evaluators: dict[str, Callable] = {}

    @classmethod
    def register_loader(cls, name: str):
        """Decorator to register a dataset loader function."""
        def decorator(fn: Callable):
            cls._loaders[name] = fn
            return fn
        return decorator

    @classmethod
    def register_evaluator(cls, name: str):
        """Decorator to register a dataset evaluator function."""
        def decorator(fn: Callable):
            cls._evaluators[name] = fn
            return fn
        return decorator

    @classmethod
    def get_loader(cls, name: str) -> Callable:
        if name not in cls._loaders:
            raise KeyError(f"Dataset loader '{name}' not registered. Available: {list(cls._loaders.keys())}")
        return cls._loaders[name]

    @classmethod
    def get_evaluator(cls, name: str) -> Optional[Callable]:
        return cls._evaluators.get(name)

    @classmethod
    def list_datasets(cls) -> list[str]:
        return list(cls._loaders.keys())


# ── Register built-in dataset loaders ─────────────────────────────────────────

@DatasetRegistry.register_loader("aime2024")
def load_aime2024(data_dir: str, split: str = "test") -> list[dict]:
    """Load AIME 2024 dataset from processed JSONL."""
    from src.utils.io import read_jsonl
    import os
    path = os.path.join(data_dir, "processed", "aime2024.jsonl")
    records = read_jsonl(path)
    return records


@DatasetRegistry.register_loader("math500")
def load_math500(data_dir: str, split: str = "test") -> list[dict]:
    """Load MATH-500 benchmark from processed JSONL."""
    from src.utils.io import read_jsonl
    import os
    path = os.path.join(data_dir, "processed", "math500.jsonl")
    return read_jsonl(path)


@DatasetRegistry.register_loader("gpqa_diamond")
def load_gpqa_diamond(data_dir: str, split: str = "test") -> list[dict]:
    """Load GPQA Diamond from processed JSONL."""
    from src.utils.io import read_jsonl
    import os
    path = os.path.join(data_dir, "processed", "gpqa_diamond.jsonl")
    return read_jsonl(path)


@DatasetRegistry.register_loader("livecodebench")
def load_livecodebench(data_dir: str, split: str = "test") -> list[dict]:
    """Load LiveCodeBench from processed JSONL."""
    from src.utils.io import read_jsonl
    import os
    path = os.path.join(data_dir, "processed", "livecodebench.jsonl")
    return read_jsonl(path)
