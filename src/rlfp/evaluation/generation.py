"""Generation utilities for evaluation."""

from __future__ import annotations

import logging
import random

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from rlfp.utils.io import read_jsonl

logger = logging.getLogger(__name__)


def _format_prompt(row: dict[str, str]) -> str:
    instruction = row.get("instruction") or row.get("prompt") or ""
    input_field = row.get("input", "")
    if input_field:
        return f"{instruction}\n{input_field}".strip()
    return instruction.strip()


def sample_dataset(data_path: str, num_samples: int) -> list[dict[str, str]]:
    rows = read_jsonl(data_path)
    if not rows:
        raise ValueError(f"No rows found in {data_path}")
    random.shuffle(rows)
    return rows[: min(num_samples, len(rows))]


def load_model_and_tokenizer(
    model_name: str, adapter_path: str | None = None
) -> tuple[AutoModelForCausalLM, AutoTokenizer, str]:
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model.to(device)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, device


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    device: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
) -> list[str]:
    outputs = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(generated[0], skip_special_tokens=True)
        outputs.append(text)
    return outputs


def run_generation_eval(
    data_path: str,
    base_model_name: str,
    adapter_path: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, list[str]]:
    """Generate outputs for base and fine-tuned models."""

    rows = sample_dataset(data_path, num_samples)
    prompts = [_format_prompt(r) for r in rows]

    base_model, base_tok, device = load_model_and_tokenizer(base_model_name, adapter_path=None)
    tuned_model, tuned_tok, tuned_device = load_model_and_tokenizer(
        base_model_name, adapter_path=adapter_path
    )

    base_outputs = generate_batch(
        base_model,
        base_tok,
        prompts,
        device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    tuned_outputs = generate_batch(
        tuned_model,
        tuned_tok,
        prompts,
        tuned_device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    references = [r.get("output") or r.get("response") or "" for r in rows]
    return {
        "prompts": prompts,
        "base_outputs": base_outputs,
        "tuned_outputs": tuned_outputs,
        "references": references,
    }
