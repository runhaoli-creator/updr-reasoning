"""Dataset-aware prompt templates for all modes."""
from __future__ import annotations

from typing import Optional


# ── Base prompt templates ─────────────────────────────────────────────────────

DIRECT_ANSWER_TEMPLATE = """Solve the following problem. Give your final answer concisely.

{question}

Answer:"""

COT_TEMPLATE = """Solve the following problem step by step. Show your reasoning, then give your final answer.

{question}

Solution:"""

UPDR_TRAINING_TEMPLATE = """Solve the following problem. First draft a solution, then if uncertain, critique, verify, repair, and give your final answer.

{question}

<draft>"""

UPDR_SHORT_TEMPLATE = """Solve the following problem. Draft a solution and give your final answer.

{question}

<draft>{draft}</draft>
<final>{final_answer}</final>"""

UPDR_FULL_TEMPLATE = """Solve the following problem. First draft a solution, then if uncertain, critique, verify, repair, and give your final answer.

{question}

<draft>{draft}</draft>
<uncertain>{uncertainty_reason}</uncertain>
<critic>{critique}</critic>
<verify>{verification}</verify>
<repair>{repair}</repair>
<final>{final_answer}</final>"""

# ── Multiple choice wrapper ──────────────────────────────────────────────────

MC_SUFFIX = """

Choices:
{choices_str}

Select the correct answer option."""


def format_choices(choices: list[str]) -> str:
    """Format choices as (A) ... (B) ... etc."""
    labels = "ABCDEFGHIJKLMNOP"
    return "\n".join(f"({labels[i]}) {c}" for i, c in enumerate(choices))


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(
    question: str,
    mode: str = "updr_train",
    choices: Optional[list[str]] = None,
    dataset_name: str = "",
    **kwargs,
) -> str:
    """Build a prompt for the given mode and dataset.

    Args:
        question: The problem text.
        mode: One of "direct", "cot", "updr_train", "updr_short", "updr_full", "teacher".
        choices: Optional list of answer choices (for MC datasets).
        dataset_name: Dataset name for any dataset-specific formatting.

    Returns:
        Formatted prompt string.
    """
    q = question.strip()

    # Append choices if present
    if choices:
        q += MC_SUFFIX.format(choices_str=format_choices(choices))

    if mode == "direct":
        return DIRECT_ANSWER_TEMPLATE.format(question=q)
    elif mode == "cot":
        return COT_TEMPLATE.format(question=q)
    elif mode == "updr_train":
        return UPDR_TRAINING_TEMPLATE.format(question=q)
    elif mode == "updr_short":
        return UPDR_SHORT_TEMPLATE.format(question=q, **kwargs)
    elif mode == "updr_full":
        return UPDR_FULL_TEMPLATE.format(question=q, **kwargs)
    elif mode == "teacher":
        # For teacher generation: ask for structured trace
        return (
            f"You are an expert teacher. Solve this problem with structured reasoning.\n\n"
            f"{q}\n\n"
            f"Provide your answer in this structure:\n"
            f"<draft> your initial attempt </draft>\n"
            f"<uncertain> reason for uncertainty (if any) </uncertain>\n"
            f"<critic> identify any flaws </critic>\n"
            f"<verify> independently verify </verify>\n"
            f"<repair> correct any errors </repair>\n"
            f"<final> final answer </final>"
        )
    else:
        raise ValueError(f"Unknown prompt mode: {mode}")


def build_training_target(
    record: dict,
    mode: str = "updr",
) -> str:
    """Build the target string for training from a unified record.

    Args:
        record: Dict with structured_trace or answer fields.
        mode: "updr" uses full structured trace, "answer_only" uses just the answer,
              "cot" uses the draft as CoT.

    Returns:
        Target string.
    """
    if mode == "updr" and record.get("structured_trace"):
        return record["structured_trace"]
    elif mode == "cot" and record.get("first_pass_draft"):
        return record["first_pass_draft"] + f"\n\nThe answer is: {record['ground_truth']}"
    else:
        return f"The answer is: {record['ground_truth']}"
