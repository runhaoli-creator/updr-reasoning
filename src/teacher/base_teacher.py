"""Base teacher interface for structured trace generation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class TeacherTrace:
    """Structured teacher trace for a single example."""
    question: str
    draft: str
    is_uncertain: bool
    uncertainty_reason: str = ""
    critique: str = ""
    verification: str = ""
    repair: str = ""
    final_answer: str = ""
    raw_text: str = ""

    def to_short_trace(self) -> str:
        """Format as short trace (draft -> final, no repair)."""
        return f"<draft>{self.draft}</draft>\n<final>{self.final_answer}</final>"

    def to_full_trace(self) -> str:
        """Format as full structured trace with repair."""
        parts = [f"<draft>{self.draft}</draft>"]
        if self.is_uncertain:
            parts.append(f"<uncertain>{self.uncertainty_reason}</uncertain>")
            parts.append(f"<critic>{self.critique}</critic>")
            parts.append(f"<verify>{self.verification}</verify>")
            parts.append(f"<repair>{self.repair}</repair>")
        parts.append(f"<final>{self.final_answer}</final>")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "draft": self.draft,
            "is_uncertain": self.is_uncertain,
            "uncertainty_reason": self.uncertainty_reason,
            "critique": self.critique,
            "verification": self.verification,
            "repair": self.repair,
            "final_answer": self.final_answer,
            "raw_text": self.raw_text,
        }


class BaseTeacher(ABC):
    """Abstract base class for teacher trace generators."""

    @abstractmethod
    def generate_trace(
        self,
        question: str,
        ground_truth: str,
        choices: Optional[list[str]] = None,
        first_pass_draft: Optional[str] = None,
        is_first_pass_correct: Optional[bool] = None,
    ) -> TeacherTrace:
        """Generate a structured teacher trace for an example.

        Args:
            question: The problem statement.
            ground_truth: The correct answer.
            choices: Optional MC choices.
            first_pass_draft: Optional initial student draft.
            is_first_pass_correct: Whether the first-pass draft is correct.

        Returns:
            TeacherTrace with structured reasoning.
        """
        ...

    def generate_traces_batch(
        self,
        examples: list[dict],
    ) -> list[TeacherTrace]:
        """Generate traces for a batch of examples."""
        return [
            self.generate_trace(
                question=ex["question"],
                ground_truth=ex["ground_truth"],
                choices=ex.get("choices"),
                first_pass_draft=ex.get("first_pass_draft"),
                is_first_pass_correct=ex.get("is_first_pass_correct"),
            )
            for ex in examples
        ]
