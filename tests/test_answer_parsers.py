"""Tests for answer parsing and normalization."""
import pytest

from src.data.preprocess_utils import normalize_math_answer, normalize_mc_answer
from src.eval.answer_parsers import (
    check_answer_correct,
    parse_math_answer,
    parse_mc_answer,
)


class TestMathNormalization:
    def test_boxed(self):
        assert normalize_math_answer("\\boxed{42}") == "42"

    def test_fraction(self):
        assert normalize_math_answer("\\frac{1}{2}") == "0.5"

    def test_plain_number(self):
        assert normalize_math_answer("42") == "42"

    def test_with_dollar(self):
        assert normalize_math_answer("$42$") == "42"

    def test_trailing_period(self):
        assert normalize_math_answer("42.") == "42"

    def test_text_wrapper(self):
        assert normalize_math_answer("\\text{hello}") == "hello"

    def test_whitespace(self):
        assert normalize_math_answer("  42  ") == "42"

    def test_float(self):
        result = normalize_math_answer("3.14159")
        assert result == "3.14159"


class TestMCNormalization:
    def test_letter(self):
        assert normalize_mc_answer("A") == "A"

    def test_parens(self):
        assert normalize_mc_answer("(B)") == "B"

    def test_lowercase(self):
        assert normalize_mc_answer("c") == "C"

    def test_with_text(self):
        assert normalize_mc_answer("(A) some text") == "A"


class TestParseMathAnswer:
    def test_final_tag(self):
        text = "Some reasoning <final>42</final>"
        assert parse_math_answer(text) == "42"

    def test_boxed(self):
        text = "The answer is \\boxed{7}"
        assert parse_math_answer(text) == "7"

    def test_answer_is_pattern(self):
        text = "After computing, the answer is 15."
        assert parse_math_answer(text) == "15"

    def test_last_line_fallback(self):
        text = "Step 1...\nStep 2...\n42"
        assert parse_math_answer(text) == "42"


class TestParseMCAnswer:
    def test_final_tag(self):
        assert parse_mc_answer("<final>B</final>") == "B"

    def test_answer_is_pattern(self):
        assert parse_mc_answer("The answer is (C)") == "C"


class TestCheckCorrect:
    def test_math_correct(self):
        assert check_answer_correct("42", "42", "math") is True

    def test_math_boxed(self):
        assert check_answer_correct("\\boxed{42}", "42", "math") is True

    def test_math_wrong(self):
        assert check_answer_correct("41", "42", "math") is False

    def test_mc_correct(self):
        assert check_answer_correct("A", "A", "mc") is True

    def test_mc_case(self):
        assert check_answer_correct("a", "A", "mc") is True
