"""Preprocess GPQA Diamond data into unified JSONL format."""
from __future__ import annotations

import argparse

from src.data.preprocess_utils import build_unified_record, normalize_mc_answer
from src.utils.io import read_jsonl, write_jsonl


def preprocess_gpqa(input_path: str, output_path: str) -> None:
    raw = read_jsonl(input_path)
    records = []

    for i, item in enumerate(raw):
        question = item.get("Question", item.get("question", ""))

        # Build choices list
        choices = []
        for key in ["Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]:
            if key in item:
                choices.append(item[key])

        # If no structured choices, try alternatives
        if not choices:
            for key in ["choice_a", "choice_b", "choice_c", "choice_d"]:
                if key in item:
                    choices.append(item[key])

        answer = item.get("Correct Answer", item.get("answer", "A"))
        # For GPQA, the correct answer is typically the first choice (A)
        # Normalize to letter
        if choices and answer in choices:
            answer_idx = choices.index(answer)
            answer_letter = chr(65 + answer_idx)  # A, B, C, D
        else:
            answer_letter = normalize_mc_answer(str(answer))

        record = build_unified_record(
            idx=i,
            dataset_name="gpqa_diamond",
            question=question,
            ground_truth=answer_letter,
            answer_type="mc",
            choices=choices if choices else None,
            difficulty_meta={"subdomain": item.get("Subdomain", "")},
            metadata={"original_idx": i},
        )
        records.append(record)

    write_jsonl(records, output_path)
    print(f"Preprocessed {len(records)} GPQA Diamond examples -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/gpqa_diamond_raw.jsonl")
    parser.add_argument("--output", default="data/processed/gpqa_diamond.jsonl")
    args = parser.parse_args()
    preprocess_gpqa(args.input, args.output)
