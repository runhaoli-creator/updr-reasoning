"""Build DPO preference pairs from structured traces.

Preference pairs:
  chosen: flawed draft -> critique/verify/repair -> correct final
  rejected: flawed draft -> wrong direct final
"""
from __future__ import annotations

import argparse

from src.data.prompting import build_prompt
from src.utils.io import read_jsonl, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_preference_pairs(input_path: str, output_path: str) -> None:
    """Build preference pairs for DPO training.

    Only creates pairs for uncertain/hard examples where repair matters.
    """
    records = read_jsonl(input_path)
    pairs = []

    for record in records:
        trace = record.get("structured_trace", "")
        if not trace or "<uncertain>" not in trace:
            # Skip easy examples (no repair needed -> no preference pair)
            continue

        # Build prompt
        prompt = build_prompt(
            question=record["question"],
            mode="updr_train",
            choices=record.get("choices"),
        )

        # Chosen: full repair trace with correct answer
        chosen = trace

        # Rejected: just the flawed draft with wrong/short answer
        draft = record.get("first_pass_draft", "")
        if not draft:
            # Extract draft from trace
            import re
            m = re.search(r"<draft>(.*?)</draft>", trace, re.DOTALL)
            draft = m.group(1) if m else ""

        rejected = f"<draft>{draft}</draft>\n<final>{draft.split('.')[-1].strip()}</final>"

        pair = {
            "id": record.get("id", ""),
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "dataset_name": record.get("dataset_name", ""),
            "ground_truth": record.get("ground_truth", ""),
        }
        pairs.append(pair)

    write_jsonl(pairs, output_path)
    logger.info(f"Built {len(pairs)} preference pairs -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input JSONL with structured traces")
    parser.add_argument("--output", required=True, help="Output preference pairs JSONL")
    args = parser.parse_args()
    build_preference_pairs(args.input, args.output)
