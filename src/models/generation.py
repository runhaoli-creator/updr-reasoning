"""Generation utilities with entropy monitoring for adaptive decoding."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer

from src.models.special_tokens import (
    ACTION_LABELS,
    TRIGGER_UNCERTAIN,
    get_updr_token_ids,
)


@dataclass
class GenerationMetadata:
    """Metadata for a single generation."""
    trigger_fired: bool = False
    trigger_position: int = -1
    num_repair_loops: int = 0
    output_token_count: int = 0
    reasoning_token_count: int = 0
    final_answer: str = ""
    full_text: str = ""
    token_entropies: list[float] = field(default_factory=list)
    token_logit_margins: list[float] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)


def compute_token_entropy(logits: torch.Tensor) -> float:
    """Compute entropy of a single token's logit distribution."""
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy.item()


def compute_logit_margin(logits: torch.Tensor) -> float:
    """Compute top-2 logit margin for a single position."""
    top2 = torch.topk(logits, k=2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]).item()


@torch.no_grad()
def adaptive_generate(
    model,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    max_new_tokens: int = 2048,
    max_repair_loops: int = 2,
    entropy_threshold: float = 2.0,
    margin_threshold: float = 1.0,
    use_trigger_head: bool = True,
    trigger_head_threshold: float = 0.5,
    temperature: float = 0.6,
    top_p: float = 0.95,
    mode: str = "adaptive",  # "direct", "cot", "always_debate", "adaptive"
    device: torch.device | str = "cuda",
) -> GenerationMetadata:
    """Adaptive UPDR generation with uncertainty monitoring.

    Modes:
      - direct: Generate short answer without structured tokens.
      - cot: Standard chain-of-thought generation.
      - always_debate: Always use full <draft>...<repair>...<final> structure.
      - adaptive: Start with <draft>, monitor uncertainty, trigger repair if needed.
    """
    model.eval()
    updr_ids = get_updr_token_ids(tokenizer)
    meta = GenerationMetadata()

    # Build initial input
    if mode == "direct":
        input_text = prompt
    elif mode == "cot":
        input_text = prompt + "\nLet me think step by step.\n"
    elif mode == "always_debate":
        input_text = prompt + "\n<draft>"
    elif mode == "adaptive":
        input_text = prompt + "\n<draft>"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    generated_ids = []
    repair_loops = 0
    in_draft = mode in ("always_debate", "adaptive")
    uncertainty_triggered = False

    eos_id = tokenizer.eos_token_id
    final_end_id = updr_ids.get("</final>")

    for step in range(max_new_tokens):
        outputs = model.base_model(
            input_ids=input_ids,
            output_hidden_states=True,
        )
        next_logits = outputs.logits[:, -1, :]  # (1, V)
        hidden = outputs.hidden_states[-1][:, -1, :]  # (1, H)

        # Record uncertainty metrics
        ent = compute_token_entropy(next_logits[0])
        margin = compute_logit_margin(next_logits[0])
        meta.token_entropies.append(ent)
        meta.token_logit_margins.append(margin)

        # ── Adaptive trigger logic ────────────────────────────────────
        if mode == "adaptive" and in_draft and not uncertainty_triggered:
            should_trigger = False

            # Check trigger head if available
            if use_trigger_head and model.trigger_head is not None:
                trigger_prob = model.trigger_head.predict(hidden.unsqueeze(1))[:, 0]
                if trigger_prob.item() > trigger_head_threshold:
                    should_trigger = True

            # Fallback: entropy/margin heuristic
            if ent > entropy_threshold or margin < margin_threshold:
                should_trigger = True

            if should_trigger and repair_loops < max_repair_loops:
                uncertainty_triggered = True
                meta.trigger_fired = True
                meta.trigger_position = len(generated_ids)
                # Inject <uncertain> token
                uncertain_id = updr_ids["<uncertain>"]
                generated_ids.append(uncertain_id)
                input_ids = torch.cat(
                    [input_ids, torch.tensor([[uncertain_id]], device=device)], dim=1
                )
                repair_loops += 1
                meta.num_repair_loops = repair_loops
                in_draft = False
                continue

        # ── Always-debate: force structured tokens ────────────────────
        if mode == "always_debate" and in_draft and step > 10:
            # After draft, force uncertain
            uncertain_id = updr_ids["<uncertain>"]
            generated_ids.append(uncertain_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[uncertain_id]], device=device)], dim=1
            )
            meta.trigger_fired = True
            meta.trigger_position = len(generated_ids) - 1
            meta.num_repair_loops = 1
            in_draft = False
            continue

        # ── Sample next token ─────────────────────────────────────────
        if temperature > 0:
            scaled = next_logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits[mask] = float("-inf")
                scaled = sorted_logits.scatter(1, sorted_idx, sorted_logits)
            probs = F.softmax(scaled, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = next_logits.argmax(dim=-1, keepdim=True)

        token_id = next_id.item()
        generated_ids.append(token_id)
        input_ids = torch.cat([input_ids, next_id], dim=1)

        # Check termination
        if token_id == eos_id or token_id == final_end_id:
            break

    # Decode and parse
    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    meta.full_text = gen_text
    meta.output_token_count = len(generated_ids)
    meta.reasoning_token_count = len(generated_ids)  # All tokens count as reasoning

    # Extract final answer
    meta.final_answer = _extract_final_answer(gen_text)
    meta.sections = _parse_sections(gen_text)

    return meta


def _extract_final_answer(text: str) -> str:
    """Extract the final answer from generation output.

    Tries extraction methods in order of specificity:
    1. <final>...</final> tags (structured UPDR output)
    2. \\boxed{...} (standard math answer format)
    3. "The answer is X" / "I get X" / "final answer is X" patterns
    4. Last non-empty line (fallback)
    """
    import re
    # Strip special/chat tokens that may leak from generation
    text = re.sub(r'<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end\|>|</s>|<s>', '', text).strip()

    # 1. Try <final> tags first (structured UPDR output)
    m = re.search(r"<final>(.*?)</final>", text, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        if inner:
            return inner

    # 1b. Try <final> without closing tag (truncated output)
    m = re.search(r"<final>\s*(.+)", text, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        if inner:
            return inner

    # 2. Try \boxed{} — handles nested braces
    idx = text.find(r"\boxed{")
    if idx != -1:
        start = idx + len(r"\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start:i-1].strip()

    # 3. Try "answer is" / "I get" patterns (search from end of text to get final answer)
    # Reverse search: find the LAST occurrence
    patterns = [
        r"[Tt]he\s+(?:final\s+)?answer\s+is[:\s]+(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
        r"[Ff]inal\s+answer\s+is[:\s]+(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
        r"[Ff]inal\s+answer[:\s]+(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
        r"[Aa]nswer\s*[:=]\s*(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
        r"I\s+get\s+(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
        r"[Tt]he\s+result\s+is\s+(.+?)(?:\.(?:\s|$)|\\n|\n|$)",
    ]
    best_match = None
    best_pos = -1
    for pat in patterns:
        for m in re.finditer(pat, text):
            if m.start() > best_pos:
                best_pos = m.start()
                best_match = m.group(1).strip()
    if best_match:
        return best_match

    # 4. Fallback: return last non-empty line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else ""


def _parse_sections(text: str) -> dict[str, str]:
    """Parse structured reasoning sections from generation output."""
    sections = {}
    for tag in ["draft", "uncertain", "critic", "verify", "repair", "final"]:
        open_tag = f"<{tag}>"
        close_tag = f"</{tag}>"
        if open_tag in text:
            start = text.index(open_tag) + len(open_tag)
            end = text.index(close_tag) if close_tag in text else len(text)
            sections[tag] = text[start:end].strip()
    return sections
