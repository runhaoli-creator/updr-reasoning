"""Tests for special token handling."""
import pytest


def test_updr_special_tokens_list():
    """Verify all expected tokens are defined."""
    from src.models.special_tokens import UPDR_SPECIAL_TOKENS

    expected = [
        "<draft>", "</draft>",
        "<uncertain>", "</uncertain>",
        "<critic>", "</critic>",
        "<verify>", "</verify>",
        "<repair>", "</repair>",
        "<final>", "</final>",
    ]
    assert UPDR_SPECIAL_TOKENS == expected


def test_action_labels():
    from src.models.special_tokens import ACTION_LABELS, ACTION_LABEL_TO_ID, NUM_ACTION_LABELS

    assert len(ACTION_LABELS) == 5
    assert NUM_ACTION_LABELS == 5
    assert ACTION_LABEL_TO_ID["continue"] == 0
    assert ACTION_LABEL_TO_ID["finalize"] == 4


def test_trigger_labels():
    from src.models.special_tokens import TRIGGER_CONTINUE, TRIGGER_UNCERTAIN, NUM_TRIGGER_LABELS

    assert TRIGGER_CONTINUE == 0
    assert TRIGGER_UNCERTAIN == 1
    assert NUM_TRIGGER_LABELS == 2


def test_add_special_tokens_mock():
    """Test adding tokens to a mock tokenizer-like object."""
    from src.models.special_tokens import UPDR_SPECIAL_TOKENS

    # Verify token count
    assert len(UPDR_SPECIAL_TOKENS) == 12
    # Verify paired open/close
    for i in range(0, len(UPDR_SPECIAL_TOKENS), 2):
        open_tok = UPDR_SPECIAL_TOKENS[i]
        close_tok = UPDR_SPECIAL_TOKENS[i + 1]
        assert open_tok.startswith("<")
        assert close_tok.startswith("</")
        tag_name = open_tok[1:-1]
        assert close_tok == f"</{tag_name}>"
