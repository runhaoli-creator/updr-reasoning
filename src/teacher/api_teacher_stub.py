"""API teacher stub for external LLM-based trace generation."""
from __future__ import annotations

from typing import Optional

from src.teacher.base_teacher import BaseTeacher, TeacherTrace
from src.utils.logging import get_logger

logger = get_logger(__name__)


class APITeacherStub(BaseTeacher):
    """Stub for API-based teacher (OpenAI, Anthropic, etc.).

    Replace the generate_trace method with actual API calls when available.
    Currently returns synthetic structured traces for testing.
    """

    def __init__(
        self,
        api_key: str = "",
        model_name: str = "gpt-4o",
        base_url: str | None = None,
        max_retries: int = 3,
        timeout: int = 60,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self.max_retries = max_retries
        self.timeout = timeout

        if not api_key:
            logger.warning("APITeacherStub: no API key provided. Using synthetic traces.")

    def generate_trace(
        self,
        question: str,
        ground_truth: str,
        choices: Optional[list[str]] = None,
        first_pass_draft: Optional[str] = None,
        is_first_pass_correct: Optional[bool] = None,
    ) -> TeacherTrace:
        """Generate a trace via API.

        TODO: Replace with actual API call when keys are available.
        """
        if self.api_key:
            return self._call_api(question, ground_truth, choices, first_pass_draft, is_first_pass_correct)

        # Synthetic fallback for development
        return self._synthetic_trace(question, ground_truth, first_pass_draft, is_first_pass_correct)

    def _call_api(
        self,
        question: str,
        ground_truth: str,
        choices: Optional[list[str]],
        first_pass_draft: Optional[str],
        is_first_pass_correct: Optional[bool],
    ) -> TeacherTrace:
        """Actual API call — to be implemented when API access is available.

        Expected implementation:
        1. Build a teacher prompt requesting structured <draft>...<final> output
        2. Call the API with retry logic
        3. Parse the response into TeacherTrace
        """
        raise NotImplementedError(
            "API teacher call not yet implemented. "
            "Set api_key='' to use synthetic traces, or implement this method."
        )

    def _synthetic_trace(
        self,
        question: str,
        ground_truth: str,
        first_pass_draft: Optional[str],
        is_first_pass_correct: Optional[bool],
    ) -> TeacherTrace:
        """Generate a synthetic trace for development and testing."""
        draft = first_pass_draft or f"Let me solve this problem. My initial approach gives: {ground_truth}"
        is_uncertain = not (is_first_pass_correct or False)

        if is_uncertain:
            return TeacherTrace(
                question=question,
                draft=draft,
                is_uncertain=True,
                uncertainty_reason="The initial approach may have errors in the reasoning steps.",
                critique="The draft solution skips important verification steps and may contain arithmetic errors.",
                verification=f"Let me independently verify: the correct answer should be {ground_truth}.",
                repair=f"After careful re-derivation, the correct answer is {ground_truth}.",
                final_answer=ground_truth,
            )
        else:
            return TeacherTrace(
                question=question,
                draft=draft,
                is_uncertain=False,
                final_answer=ground_truth,
            )
