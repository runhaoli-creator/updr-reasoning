"""Preprocessing utilities for raw datasets into unified JSONL format."""
from __future__ import annotations

import hashlib
import re
from typing import Optional


def _extract_boxed_content(text: str) -> str | None:
    """Extract content from \\boxed{...} handling nested braces."""
    idx = text.find(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i-1] if depth == 0 else None


def make_record_id(dataset_name: str, idx: int, question: str) -> str:
    """Create a deterministic unique ID for a record."""
    h = hashlib.md5(f"{dataset_name}:{idx}:{question[:100]}".encode()).hexdigest()[:12]
    return f"{dataset_name}_{idx}_{h}"


def normalize_math_answer(answer: str) -> str:
    """Normalize a math answer for comparison.

    Handles:
      - \\boxed{} extraction
      - whitespace
      - LaTeX fraction normalization
      - numeric string normalization
    """
    answer = answer.strip()
    # Strip common special/chat tokens that may leak from generation
    answer = re.sub(r'<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end\|>|</s>|<s>', '', answer).strip()

    # Extract from \\boxed{} — handles nested braces
    boxed_match = _extract_boxed_content(answer)
    if boxed_match is not None:
        answer = boxed_match

    # Remove dollar signs and spaces
    answer = answer.replace("$", "").strip()

    # Normalize fractions: \frac{a}{b} -> a/b
    answer = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1/\2", answer)

    # Remove \text{} wrappers
    answer = re.sub(r"\\text\{([^}]*)\}", r"\1", answer)

    # Remove trailing period
    answer = answer.rstrip(".")

    # Try to evaluate as number
    try:
        val = float(eval(answer))
        if val == int(val):
            return str(int(val))
        return f"{val:.6g}"
    except Exception:
        pass

    return answer.strip()


def normalize_mc_answer(answer: str) -> str:
    """Normalize a multiple-choice answer to a single uppercase letter.

    Only returns a letter if we're confident it's an actual MC answer,
    not just any text that starts with a letter.
    """
    answer = answer.strip()
    if not answer:
        return answer

    # Exact single letter (possibly in parens)
    m = re.match(r"^\(?([A-Da-d])\)?\.?$", answer)
    if m:
        return m.group(1).upper()

    # "A" or "(A)" with optional trailing punctuation/whitespace
    m = re.match(r"^\(?([A-Da-d])\)?[\s.:,]*$", answer)
    if m:
        return m.group(1).upper()

    # If it's a longer string, don't blindly extract first letter
    # Only match if the string starts with a clear letter pattern like "A." or "(B)"
    m = re.match(r"^\(?([A-Da-d])\)[.\s]", answer)
    if m:
        return m.group(1).upper()

    m = re.match(r"^([A-Da-d])\.\s", answer)
    if m:
        return m.group(1).upper()

    return answer.upper()[:1] if len(answer) == 1 and answer.isalpha() else answer


def build_unified_record(
    idx: int,
    dataset_name: str,
    question: str,
    ground_truth: str,
    answer_type: str = "math",
    choices: Optional[list[str]] = None,
    difficulty_meta: Optional[dict] = None,
    first_pass_draft: Optional[str] = None,
    structured_trace: Optional[str] = None,
    trigger_labels: Optional[list[int]] = None,
    action_labels: Optional[list[int]] = None,
    teacher_final_answer: Optional[str] = None,
    metadata: Optional[dict] = None,
) -> dict:
    """Build a unified JSONL record."""
    return {
        "id": make_record_id(dataset_name, idx, question),
        "dataset_name": dataset_name,
        "question": question,
        "choices": choices,
        "ground_truth": ground_truth,
        "answer_type": answer_type,
        "difficulty_meta": difficulty_meta or {},
        "first_pass_draft": first_pass_draft,
        "structured_trace": structured_trace,
        "trigger_labels": trigger_labels,
        "action_labels": action_labels,
        "teacher_final_answer": teacher_final_answer,
        "metadata": metadata or {},
    }


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract answer from \\boxed{...} in text, handling nested braces."""
    result = _extract_boxed_content(text)
    return result


def extract_final_answer_from_text(text: str) -> str:
    """Try multiple extraction patterns."""
    # Try <final> tag
    m = re.search(r"<final>(.*?)</final>", text, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Try \\boxed
    boxed = extract_boxed_answer(text)
    if boxed:
        return boxed

    # Try "The answer is X"
    m = re.search(r"[Tt]he (?:final )?answer is[:\s]*(.+?)(?:\.|$)", text)
    if m:
        return m.group(1).strip()

    # Fallback: last line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else ""
