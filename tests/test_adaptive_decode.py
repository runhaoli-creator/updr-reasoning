"""Tests for adaptive decoding logic."""
import pytest

from src.models.generation import (
    _extract_final_answer,
    _parse_sections,
    GenerationMetadata,
)


class TestExtractFinalAnswer:
    def test_with_tags(self):
        text = "Some text <final>42</final> more text"
        assert _extract_final_answer(text) == "42"

    def test_without_closing_tag(self):
        text = "Some text <final>42"
        assert _extract_final_answer(text) == "42"

    def test_no_tags(self):
        text = "Line 1\nLine 2\n42"
        assert _extract_final_answer(text) == "42"

    def test_empty(self):
        assert _extract_final_answer("") == ""


class TestParseSections:
    def test_full_trace(self):
        text = (
            "<draft>initial attempt</draft>"
            "<uncertain>not sure</uncertain>"
            "<critic>flaw here</critic>"
            "<verify>checking</verify>"
            "<repair>fixed</repair>"
            "<final>42</final>"
        )
        sections = _parse_sections(text)
        assert sections["draft"] == "initial attempt"
        assert sections["uncertain"] == "not sure"
        assert sections["critic"] == "flaw here"
        assert sections["verify"] == "checking"
        assert sections["repair"] == "fixed"
        assert sections["final"] == "42"

    def test_short_trace(self):
        text = "<draft>quick solve</draft><final>7</final>"
        sections = _parse_sections(text)
        assert "draft" in sections
        assert "final" in sections
        assert "uncertain" not in sections

    def test_no_sections(self):
        sections = _parse_sections("plain text answer")
        assert sections == {}


class TestGenerationMetadata:
    def test_defaults(self):
        meta = GenerationMetadata()
        assert meta.trigger_fired is False
        assert meta.num_repair_loops == 0
        assert meta.output_token_count == 0
        assert meta.final_answer == ""
        assert meta.sections == {}
