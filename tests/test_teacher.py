"""Tests for teacher trace generation."""
import pytest

from src.teacher.base_teacher import TeacherTrace
from src.teacher.api_teacher_stub import APITeacherStub


class TestTeacherTrace:
    def test_short_trace(self):
        trace = TeacherTrace(
            question="What is 2+2?",
            draft="2+2=4",
            is_uncertain=False,
            final_answer="4",
        )
        result = trace.to_short_trace()
        assert "<draft>" in result
        assert "<final>4</final>" in result
        assert "<uncertain>" not in result

    def test_full_trace(self):
        trace = TeacherTrace(
            question="Hard problem",
            draft="Wrong attempt",
            is_uncertain=True,
            uncertainty_reason="Might be wrong",
            critique="Step 2 is incorrect",
            verification="Checking independently",
            repair="Corrected step 2",
            final_answer="42",
        )
        result = trace.to_full_trace()
        assert "<draft>" in result
        assert "<uncertain>" in result
        assert "<critic>" in result
        assert "<verify>" in result
        assert "<repair>" in result
        assert "<final>42</final>" in result

    def test_to_dict(self):
        trace = TeacherTrace(
            question="Q", draft="D", is_uncertain=True, final_answer="A"
        )
        d = trace.to_dict()
        assert d["question"] == "Q"
        assert d["is_uncertain"] is True


class TestAPITeacherStub:
    def test_synthetic_easy(self):
        teacher = APITeacherStub()  # No API key -> synthetic
        trace = teacher.generate_trace(
            question="What is 1+1?",
            ground_truth="2",
            is_first_pass_correct=True,
        )
        assert trace.final_answer == "2"
        assert trace.is_uncertain is False

    def test_synthetic_hard(self):
        teacher = APITeacherStub()
        trace = teacher.generate_trace(
            question="Hard integral",
            ground_truth="pi",
            is_first_pass_correct=False,
        )
        assert trace.is_uncertain is True
        assert trace.final_answer == "pi"
        assert trace.critique != ""
