"""Preprocess MATH-500 data into unified JSONL format."""
from __future__ import annotations

import argparse

from src.data.preprocess_utils import build_unified_record, normalize_math_answer
from src.utils.io import read_jsonl, write_jsonl


def preprocess_math500(input_path: str, output_path: str) -> None:
    raw = read_jsonl(input_path)
    records = []

    for i, item in enumerate(raw):
        question = item.get("problem", item.get("question", ""))
        answer = str(item.get("answer", item.get("solution", "")))
        level = item.get("level", item.get("difficulty", ""))
        subject = item.get("type", item.get("subject", ""))

        record = build_unified_record(
            idx=i,
            dataset_name="math500",
            question=question,
            ground_truth=normalize_math_answer(answer),
            answer_type="math",
            difficulty_meta={"level": level, "subject": subject},
            metadata={"original_idx": i},
        )
        records.append(record)

    write_jsonl(records, output_path)
    print(f"Preprocessed {len(records)} MATH-500 examples -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/math500_raw.jsonl")
    parser.add_argument("--output", default="data/processed/math500.jsonl")
    args = parser.parse_args()
    preprocess_math500(args.input, args.output)
