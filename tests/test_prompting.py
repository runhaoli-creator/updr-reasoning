"""Tests for prompting templates."""
import pytest

from src.data.prompting import build_prompt, build_training_target, format_choices


class TestBuildPrompt:
    def test_direct_mode(self):
        prompt = build_prompt("What is 2+2?", mode="direct")
        assert "2+2" in prompt
        assert "Answer:" in prompt

    def test_cot_mode(self):
        prompt = build_prompt("What is 2+2?", mode="cot")
        assert "step by step" in prompt

    def test_updr_train_mode(self):
        prompt = build_prompt("What is 2+2?", mode="updr_train")
        assert "<draft>" in prompt

    def test_mc_choices(self):
        prompt = build_prompt(
            "Which is largest?",
            mode="direct",
            choices=["Cat", "Dog", "Elephant"],
        )
        assert "(A) Cat" in prompt
        assert "(B) Dog" in prompt
        assert "(C) Elephant" in prompt

    def test_teacher_mode(self):
        prompt = build_prompt("Solve x^2=4", mode="teacher")
        assert "teacher" in prompt.lower() or "structured" in prompt.lower()

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            build_prompt("test", mode="nonexistent")


class TestBuildTrainingTarget:
    def test_updr_with_trace(self):
        record = {"structured_trace": "<draft>...</draft>", "ground_truth": "42"}
        target = build_training_target(record, mode="updr")
        assert "<draft>" in target

    def test_answer_only(self):
        record = {"ground_truth": "42"}
        target = build_training_target(record, mode="answer_only")
        assert "42" in target

    def test_cot_with_draft(self):
        record = {"first_pass_draft": "Step 1...", "ground_truth": "42"}
        target = build_training_target(record, mode="cot")
        assert "Step 1" in target
        assert "42" in target


class TestFormatChoices:
    def test_basic(self):
        result = format_choices(["Alpha", "Beta", "Gamma"])
        assert "(A) Alpha" in result
        assert "(B) Beta" in result
        assert "(C) Gamma" in result
