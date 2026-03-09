"""Build structured teacher traces for UPDR training data.

This script:
1. Loads preprocessed dataset records
2. For each example, generates a first-pass draft (or loads cached)
3. Determines if draft is correct/uncertain
4. Generates short trace for easy examples, full repair trace for hard ones
5. Outputs unified training JSONL with structured traces and labels
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.data.preprocess_utils import normalize_math_answer, check_answer_type_match
from src.teacher.api_teacher_stub import APITeacherStub
from src.teacher.cached_teacher import CachedTeacher
from src.teacher.local_teacher_stub import LocalTeacherStub
from src.models.special_tokens import (
    ACTION_LABEL_TO_ID,
    TRIGGER_CONTINUE,
    TRIGGER_UNCERTAIN,
)
from src.utils.io import read_jsonl, write_jsonl
from src.utils.logging import get_logger

logger = get_logger(__name__)


def check_answer_type_match(predicted: str, ground_truth: str, answer_type: str = "math") -> bool:
    """Quick check if predicted matches ground truth."""
    if answer_type == "math":
        return normalize_math_answer(predicted) == normalize_math_answer(ground_truth)
    return predicted.strip().lower() == ground_truth.strip().lower()


def build_structured_traces(
    input_path: str,
    output_path: str,
    teacher_type: str = "synthetic",
    teacher_model: str = "",
    cache_path: str = "data/cache/teacher_traces.jsonl",
    first_pass_path: str = "",
) -> None:
    """Build structured traces for training."""
    records = read_jsonl(input_path)
    logger.info(f"Building traces for {len(records)} examples")

    # Initialize teacher
    if teacher_type == "cached":
        teacher = CachedTeacher(cache_path)
    elif teacher_type == "local":
        teacher = LocalTeacherStub(model_name_or_path=teacher_model)
    elif teacher_type == "api":
        teacher = APITeacherStub()
    else:
        teacher = APITeacherStub()  # Falls back to synthetic

    # Load first-pass drafts if available
    first_pass_map = {}
    if first_pass_path and Path(first_pass_path).exists():
        first_pass_records = read_jsonl(first_pass_path)
        for r in first_pass_records:
            first_pass_map[r.get("id", "")] = r

    output_records = []
    for i, record in enumerate(records):
        # Check if we have a first pass
        fp = first_pass_map.get(record.get("id", ""), {})
        first_pass_draft = fp.get("draft", fp.get("response", ""))
        is_correct = fp.get("is_correct", None)

        if is_correct is None and first_pass_draft:
            is_correct = check_answer_type_match(
                first_pass_draft,
                record["ground_truth"],
                record.get("answer_type", "math"),
            )

        # Generate teacher trace
        trace = teacher.generate_trace(
            question=record["question"],
            ground_truth=record["ground_truth"],
            choices=record.get("choices"),
            first_pass_draft=first_pass_draft,
            is_first_pass_correct=is_correct,
        )

        # Format trace string
        if trace.is_uncertain:
            structured_trace = trace.to_full_trace()
        else:
            structured_trace = trace.to_short_trace()

        # Update record
        record["first_pass_draft"] = first_pass_draft or trace.draft
        record["structured_trace"] = structured_trace
        record["teacher_final_answer"] = trace.final_answer

        output_records.append(record)

        if (i + 1) % 100 == 0:
            logger.info(f"  Processed {i+1}/{len(records)}")

    write_jsonl(output_records, output_path)
    logger.info(f"Saved {len(output_records)} traced records -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input processed JSONL")
    parser.add_argument("--output", required=True, help="Output JSONL with traces")
    parser.add_argument("--teacher", default="synthetic", choices=["synthetic", "cached", "local", "api"])
    parser.add_argument("--teacher_model", default="", help="Path for local teacher model")
    parser.add_argument("--cache", default="data/cache/teacher_traces.jsonl")
    parser.add_argument("--first_pass", default="", help="JSONL with first-pass drafts")
    args = parser.parse_args()

    build_structured_traces(
        input_path=args.input,
        output_path=args.output,
        teacher_type=args.teacher,
        teacher_model=args.teacher_model,
        cache_path=args.cache,
        first_pass_path=args.first_pass,
    )
