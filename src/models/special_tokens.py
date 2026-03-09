"""Special structured reasoning tokens for UPDR."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

# ── UPDR structured reasoning tokens ──────────────────────────────────────────
UPDR_SPECIAL_TOKENS = [
    "<draft>",
    "</draft>",
    "<uncertain>",
    "</uncertain>",
    "<critic>",
    "</critic>",
    "<verify>",
    "</verify>",
    "<repair>",
    "</repair>",
    "<final>",
    "</final>",
]

# Mapping from token string to a short semantic label
TOKEN_ROLES = {
    "<draft>": "draft_start",
    "</draft>": "draft_end",
    "<uncertain>": "uncertain_start",
    "</uncertain>": "uncertain_end",
    "<critic>": "critic_start",
    "</critic>": "critic_end",
    "<verify>": "verify_start",
    "</verify>": "verify_end",
    "<repair>": "repair_start",
    "</repair>": "repair_end",
    "<final>": "final_start",
    "</final>": "final_end",
}

# Action labels used by the action classification head
ACTION_LABELS = ["continue", "critique", "verify", "repair", "finalize"]
ACTION_LABEL_TO_ID = {label: i for i, label in enumerate(ACTION_LABELS)}
NUM_ACTION_LABELS = len(ACTION_LABELS)

# Trigger labels (binary: 0=continue, 1=trigger uncertainty)
TRIGGER_CONTINUE = 0
TRIGGER_UNCERTAIN = 1
NUM_TRIGGER_LABELS = 2


def add_special_tokens(tokenizer: "PreTrainedTokenizer") -> int:
    """Add UPDR special tokens to the tokenizer.

    Returns:
        Number of tokens actually added (0 if all already present).
    """
    existing = set(tokenizer.get_vocab().keys())
    new_tokens = [t for t in UPDR_SPECIAL_TOKENS if t not in existing]
    if not new_tokens:
        return 0
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
    return num_added


def get_token_id(tokenizer: "PreTrainedTokenizer", token_str: str) -> int:
    """Get the token ID for a UPDR special token."""
    token_id = tokenizer.convert_tokens_to_ids(token_str)
    if token_id is not None and token_id != tokenizer.unk_token_id:
        return token_id

    try:
        ids = tokenizer.encode(token_str, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer(token_str)
        ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
        if getattr(tokenizer, "bos_token_id", None) is not None and ids and ids[0] == tokenizer.bos_token_id:
            ids = ids[1:]
        if getattr(tokenizer, "eos_token_id", None) is not None and ids and ids[-1] == tokenizer.eos_token_id:
            ids = ids[:-1]

    if len(ids) != 1:
        raise ValueError(
            f"Token '{token_str}' did not encode to a single ID (got {ids}). "
            "Ensure add_special_tokens() was called."
        )
    return ids[0]


def get_updr_token_ids(tokenizer: "PreTrainedTokenizer") -> dict[str, int]:
    """Get a dict mapping each UPDR token string to its ID."""
    return {tok: get_token_id(tokenizer, tok) for tok in UPDR_SPECIAL_TOKENS}
