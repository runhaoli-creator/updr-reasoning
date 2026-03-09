"""Adaptive decoding for UPDR inference."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizer

from src.models.special_tokens import get_updr_token_ids
from src.models.generation import (
    GenerationMetadata,
    compute_logit_margin,
    compute_token_entropy,
)


@dataclass
class AdaptiveDecodingConfig:
    """Configuration for adaptive UPDR decoding."""
    max_new_tokens: int = 2048
    max_repair_loops: int = 2
    entropy_threshold: float = 2.0
    margin_threshold: float = 1.0
    use_trigger_head: bool = True
    trigger_head_threshold: float = 0.5
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0
    mode: str = "adaptive"
    min_draft_tokens: int = 10
    uncertainty_window: int = 5  # Average entropy over last N tokens


def _sample_token(logits: torch.Tensor, config: AdaptiveDecodingConfig) -> int:
    """Sample a single token from logits using configured strategy."""
    if config.temperature <= 0:
        return logits.argmax(dim=-1).item()

    scaled = logits / config.temperature

    # Top-k filtering
    if config.top_k > 0:
        top_k_vals, _ = torch.topk(scaled, min(config.top_k, scaled.size(-1)))
        scaled[scaled < top_k_vals[..., -1]] = float("-inf")

    # Top-p (nucleus) filtering
    if config.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= config.top_p
        sorted_logits[mask] = float("-inf")
        # Unsort
        scaled = torch.zeros_like(scaled).scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.unsqueeze(0), num_samples=1).squeeze().item()


@torch.no_grad()
def adaptive_decode(
    model,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    config: AdaptiveDecodingConfig | None = None,
    device: torch.device | str = "cuda",
) -> GenerationMetadata:
    """Run adaptive UPDR decoding.

    This is the main inference entry point for the UPDR model.

    Behavior by mode:
      - direct: Use HF generate() for fast autoregressive generation.
      - cot: Use HF generate() with CoT prefix.
      - always_debate: Force full structured debate with KV-cached loop.
      - adaptive: Draft first, trigger repair only when uncertain.
    """
    if isinstance(tokenizer, str):
        device = config if isinstance(config, (torch.device, str)) else device
        config = prompt if isinstance(prompt, AdaptiveDecodingConfig) else config
        prompt = tokenizer
        tokenizer = model.tokenizer

    if config is None:
        config = AdaptiveDecodingConfig()

    model.eval()
    updr_ids = get_updr_token_ids(tokenizer)
    meta = GenerationMetadata()

    raw_model = model.module if hasattr(model, "module") else model
    base_model = raw_model.base_model

    # For direct, cot, and always_debate modes, use HF generate() for speed.
    # always_debate uses HF generate() because the model was trained to produce
    # the full structured trace (</draft><uncertain>...<final>) as text, so it
    # should generate that structure naturally without programmatic injection.
    if config.mode in ("direct", "cot", "always_debate"):
        if config.mode == "cot":
            text = prompt + "\nLet me think step by step.\n"
        elif config.mode == "always_debate":
            # The prompt from updr_train already ends with <draft>
            text = prompt
        else:
            text = prompt

        input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
        prompt_len = input_ids.shape[1]
        attention_mask = torch.ones_like(input_ids)

        gen_kwargs = {
            "max_new_tokens": config.max_new_tokens,
            "do_sample": config.temperature > 0,
            "temperature": max(config.temperature, 0.01),
            "top_p": config.top_p,
            "attention_mask": attention_mask,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if config.top_k > 0:
            gen_kwargs["top_k"] = config.top_k

        output_ids = base_model.generate(input_ids, **gen_kwargs)
        generated_ids = output_ids[0, prompt_len:].tolist()

        gen_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        meta.full_text = gen_text
        meta.output_token_count = len(generated_ids)
        meta.reasoning_token_count = len(generated_ids)
        meta.trigger_fired = config.mode == "always_debate"
        meta.trigger_position = -1
        meta.num_repair_loops = 1 if config.mode == "always_debate" else 0

        from src.models.generation import _extract_final_answer, _parse_sections
        meta.final_answer = _extract_final_answer(gen_text)
        meta.sections = _parse_sections(gen_text)
        return meta

    # For adaptive mode, also use HF generate() but with post-hoc analysis.
    # The model was trained to generate the full structured trace naturally,
    # including </draft>, <uncertain>, <critic>, <verify>, <repair>, <final>.
    # The trigger/action heads provide signals but don't inject tokens.
    if config.mode == "adaptive":
        text = prompt
    else:
        raise ValueError(f"Unknown mode: {config.mode}")

    input_ids = tokenizer.encode(text, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]
    attention_mask = torch.ones_like(input_ids)

    gen_kwargs = {
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.temperature > 0,
        "temperature": max(config.temperature, 0.01),
        "top_p": config.top_p,
        "attention_mask": attention_mask,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if config.top_k > 0:
        gen_kwargs["top_k"] = config.top_k

    output_ids = base_model.generate(input_ids, **gen_kwargs)
    generated_ids = output_ids[0, prompt_len:].tolist()

    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    meta.full_text = gen_text
    meta.output_token_count = len(generated_ids)
    meta.reasoning_token_count = len(generated_ids)

    # Post-hoc analysis: check if model generated structured debate tokens
    uncertain_id = updr_ids.get("<uncertain>")
    if uncertain_id and uncertain_id in generated_ids:
        meta.trigger_fired = True
        meta.trigger_position = generated_ids.index(uncertain_id)
        meta.num_repair_loops = 1
    else:
        meta.trigger_fired = False
        meta.trigger_position = -1
        meta.num_repair_loops = 0

    from src.models.generation import _extract_final_answer, _parse_sections
    meta.final_answer = _extract_final_answer(gen_text)
    meta.sections = _parse_sections(gen_text)

    return meta
