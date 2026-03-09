"""Answer parsing and normalization for evaluation."""
from __future__ import annotations

import re
from typing import Optional

from src.data.preprocess_utils import normalize_math_answer, normalize_mc_answer


def parse_math_answer(text: str) -> str:
    """Extract and normalize a math answer from model output."""
    # Strip special/chat tokens
    text = re.sub(r'<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end\|>|</s>|<s>', '', text).strip()
    # Try <final> tag first
    m = re.search(r"<final>(.*?)</final>", text, re.DOTALL)
    if m:
        return normalize_math_answer(m.group(1))

    # Try \\boxed{}
    m = re.search(r"\\boxed\{(.+?)\}", text)
    if m:
        return normalize_math_answer(m.group(1))

    # Try "answer is" / "result is" / "value is" / "equals" patterns — find LAST match
    patterns = [
        r"(?:final\s+)?answer\s*(?:is|:)\s*\$?([^\.\n\$]+)",
        r"(?:the\s+)?(?:result|value|sum|product|remainder|answer)\s+(?:is|=|equals?)\s*\$?([^\.\n\$]+)",
        r"=\s*\$?(-?[\d\./]+(?:\s*/\s*\d+)?)\s*(?:\.|$)",
        r"(?:therefore|thus|so),?\s+(?:the\s+)?(?:\w+\s+){0,5}(?:is|are|equals?)\s*\$?(-?[\d\./]+)",
    ]
    best_match = None
    best_pos = -1
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            if m.start() > best_pos:
                best_pos = m.start()
                # Use last capture group that is non-empty
                groups = [g for g in m.groups() if g]
                if groups:
                    best_match = groups[-1].strip()
    if best_match:
        return normalize_math_answer(best_match)

    # Fallback: if the last line is a short expression (likely an answer), return it
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        # If last line is short (< 80 chars), return it as potential answer
        if len(last) < 80:
            return normalize_math_answer(last)
        # Otherwise try to extract a number/fraction at the end
        m = re.search(r'(-?[\d\./]+(?:\s*/\s*\d+)?)\s*\.?\s*$', last)
        if m:
            return normalize_math_answer(m.group(1))
        return normalize_math_answer(last)
    return ""


def parse_mc_answer(text: str) -> str:
    """Extract a multiple-choice answer letter from model output."""
    # Strip special/chat tokens
    text = re.sub(r'<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end\|>|</s>|<s>', '', text).strip()
    # Try <final> tag
    m = re.search(r"<final>(.*?)</final>", text, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        letter = re.match(r"^\(?([A-Da-d])\)?\.?$", inner)
        if letter:
            return letter.group(1).upper()
        # If <final> has more content, try to extract from it
        letter = re.search(r"\b([A-Da-d])\b", inner)
        if letter:
            return letter.group(1).upper()

    # Try \boxed{A}
    m = re.search(r"\\boxed\{([A-Da-d])\}", text)
    if m:
        return m.group(1).upper()

    # Try "answer is (X)" or "answer is X" — find LAST occurrence
    matches = list(re.finditer(r"answer\s*(?:is|:)\s*\(?([A-Da-d])\)?", text, re.IGNORECASE))
    if matches:
        return matches[-1].group(1).upper()

    # Try "I think it's (X)" or "I believe the answer is (X)"
    matches = list(re.finditer(r"(?:think|believe|choose|select|pick)\s+.*?\(?([A-Da-d])\)?", text, re.IGNORECASE))
    if matches:
        return matches[-1].group(1).upper()

    # Try standalone letter at very end of text (within last 20 chars)
    tail = text.strip()[-20:] if len(text.strip()) > 20 else text.strip()
    m = re.search(r"\b([A-Da-d])\b\s*\.?\s*$", tail)
    if m:
        return m.group(1).upper()

    # Last resort: DO NOT just return first letter of arbitrary text
    return ""


def parse_code_answer(text: str) -> str:
    """Extract code output answer."""
    # Try <final> tag
    m = re.search(r"<final>(.*?)</final>", text, re.DOTALL)
    if m:
        return m.group(1).strip()

    # Try code block
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()

    return text.strip()


def get_answer_parser(answer_type: str):
    """Get the appropriate answer parser for a dataset type."""
    parsers = {
        "math": parse_math_answer,
        "mc": parse_mc_answer,
        "multiple_choice": parse_mc_answer,
        "code": parse_code_answer,
    }
    return parsers.get(answer_type, parse_math_answer)


def check_answer_correct(predicted: str, ground_truth: str, answer_type: str = "math",
                         full_generation: str = "") -> bool:
    """Check if predicted answer matches ground truth.

    Args:
        predicted: The extracted predicted answer (from meta.final_answer).
        ground_truth: The ground truth answer.
        answer_type: "math", "mc", or "multiple_choice".
        full_generation: Optional full generation text for fallback re-parsing.
    """
    parser = get_answer_parser(answer_type)

    if answer_type in ("mc", "multiple_choice"):
        pred_normalized = parse_mc_answer(predicted)
        gt_normalized = normalize_mc_answer(ground_truth)
        if pred_normalized and gt_normalized and pred_normalized.lower() == gt_normalized.lower():
            return True
        # Fallback: try parsing from full generation
        if full_generation:
            pred_from_full = parse_mc_answer(full_generation)
            if pred_from_full and gt_normalized and pred_from_full.lower() == gt_normalized.lower():
                return True
        return False
    else:
        # Math answer
        pred_normalized = normalize_math_answer(predicted)
        gt_normalized = normalize_math_answer(ground_truth)
        if pred_normalized and gt_normalized and pred_normalized.lower() == gt_normalized.lower():
            return True
        # Fallback: try parsing from full generation
        if full_generation:
            pred_from_full = parse_math_answer(full_generation)
            if pred_from_full and gt_normalized and pred_from_full.lower() == gt_normalized.lower():
                return True
        return False
