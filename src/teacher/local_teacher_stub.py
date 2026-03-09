"""Local teacher stub using a local HF model for trace generation."""
from __future__ import annotations

from typing import Optional

import torch

from src.teacher.base_teacher import BaseTeacher, TeacherTrace
from src.data.prompting import build_prompt
from src.data.preprocess_utils import extract_final_answer_from_text
from src.utils.logging import get_logger

logger = get_logger(__name__)


class LocalTeacherStub(BaseTeacher):
    """Teacher that uses a local HF model for trace generation.

    This is a stub that generates traces by:
    1. Running the model with a teacher prompt
    2. Parsing the output into structured sections

    For actual teacher generation, use a large model (e.g., Qwen-72B, GPT-4).
    """

    def __init__(
        self,
        model_name_or_path: str = "",
        device: str = "cuda",
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Lazy-load the teacher model."""
        if self._model is not None:
            return

        if not self.model_name_or_path:
            logger.warning("LocalTeacherStub: no model path provided. Using synthetic traces.")
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading local teacher model: {self.model_name_or_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self._model.eval()

    def generate_trace(
        self,
        question: str,
        ground_truth: str,
        choices: Optional[list[str]] = None,
        first_pass_draft: Optional[str] = None,
        is_first_pass_correct: Optional[bool] = None,
    ) -> TeacherTrace:
        self._load_model()

        if self._model is None:
            # Synthetic fallback
            return self._synthetic_trace(question, ground_truth, first_pass_draft, is_first_pass_correct)

        prompt = build_prompt(
            question=question,
            mode="teacher",
            choices=choices,
        )

        input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                top_p=0.95,
            )

        gen_ids = output_ids[0][input_ids.shape[1]:]
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=False)

        return self._parse_teacher_output(question, ground_truth, text, first_pass_draft, is_first_pass_correct)

    def _parse_teacher_output(
        self,
        question: str,
        ground_truth: str,
        text: str,
        first_pass_draft: Optional[str],
        is_first_pass_correct: Optional[bool],
    ) -> TeacherTrace:
        """Parse structured output from teacher model."""
        import re

        def extract_section(tag: str) -> str:
            m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
            return m.group(1).strip() if m else ""

        draft = extract_section("draft") or first_pass_draft or ""
        uncertain = extract_section("uncertain")
        critique = extract_section("critic")
        verify = extract_section("verify")
        repair = extract_section("repair")
        final = extract_section("final") or extract_final_answer_from_text(text) or ground_truth

        is_uncertain = bool(uncertain or critique or repair)

        return TeacherTrace(
            question=question,
            draft=draft,
            is_uncertain=is_uncertain,
            uncertainty_reason=uncertain,
            critique=critique,
            verification=verify,
            repair=repair,
            final_answer=final,
            raw_text=text,
        )

    def _synthetic_trace(
        self,
        question: str,
        ground_truth: str,
        first_pass_draft: Optional[str],
        is_first_pass_correct: Optional[bool],
    ) -> TeacherTrace:
        """Synthetic fallback when no model is available."""
        draft = first_pass_draft or f"Attempting to solve: the answer is {ground_truth}"
        is_uncertain = not (is_first_pass_correct or False)

        if is_uncertain:
            return TeacherTrace(
                question=question,
                draft=draft,
                is_uncertain=True,
                uncertainty_reason="Potential errors in initial reasoning.",
                critique="The initial draft may contain logical gaps.",
                verification=f"Independently checking: the answer is {ground_truth}.",
                repair=f"Corrected reasoning leads to {ground_truth}.",
                final_answer=ground_truth,
            )
        return TeacherTrace(
            question=question,
            draft=draft,
            is_uncertain=False,
            final_answer=ground_truth,
        )
