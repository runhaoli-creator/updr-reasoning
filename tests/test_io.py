"""Tests for I/O utilities."""
import json
import tempfile
from pathlib import Path

import pytest

from src.utils.io import read_jsonl, write_jsonl, read_json, write_json


class TestJsonl:
    def test_write_and_read(self):
        records = [{"a": 1, "b": "hello"}, {"a": 2, "b": "world"}]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        write_jsonl(records, path)
        loaded = read_jsonl(path)
        assert loaded == records

    def test_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write("")
            path = f.name

        loaded = read_jsonl(path)
        assert loaded == []


class TestJson:
    def test_write_and_read(self):
        obj = {"key": "value", "num": 42}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = f.name

        write_json(obj, path)
        loaded = read_json(path)
        assert loaded == obj
