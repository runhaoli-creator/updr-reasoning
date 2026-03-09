"""Preprocess AIME 2024 data into unified JSONL format."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.preprocess_utils import build_unified_record, normalize_math_answer
from src.utils.io import read_jsonl, write_jsonl


def preprocess_aime(input_path: str, output_path: str) -> None:
    """Convert raw AIME 2024 data to unified format."""
    raw = read_jsonl(input_path)
    records = []

    for i, item in enumerate(raw):
        # Adapt field names based on actual data format
        question = item.get("problem", item.get("question", ""))
        answer = str(item.get("answer", item.get("expected_answer", "")))

        record = build_unified_record(
            idx=i,
            dataset_name="aime2024",
            question=question,
            ground_truth=normalize_math_answer(answer),
            answer_type="math",
            difficulty_meta={"level": "competition", "source": "aime2024"},
            metadata={"original_idx": i},
        )
        records.append(record)

    write_jsonl(records, output_path)
    print(f"Preprocessed {len(records)} AIME 2024 examples -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/aime2024_raw.jsonl")
    parser.add_argument("--output", default="data/processed/aime2024.jsonl")
    args = parser.parse_args()
    preprocess_aime(args.input, args.output)
