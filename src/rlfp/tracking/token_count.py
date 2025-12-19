"""Token counting utilities for cost estimation."""

from __future__ import annotations

from collections.abc import Iterable

from transformers import PreTrainedTokenizerBase


def _format_example(example: dict[str, str]) -> str:
    instruction = example.get("instruction", example.get("prompt", ""))
    input_field = example.get("input", "")
    output = example.get("output", example.get("response", ""))
    if input_field:
        prompt = f"{instruction}\n{input_field}"
    else:
        prompt = instruction
    return f"{prompt}\n{output}"


def count_train_tokens(
    examples: Iterable[dict[str, str]], tokenizer: PreTrainedTokenizerBase
) -> int:
    """Count total tokens for training (prompt + output)."""

    total = 0
    for ex in examples:
        text = _format_example(ex)
        total += len(tokenizer.encode(text, add_special_tokens=False))
    return total


def count_eval_tokens(outputs: list[str], tokenizer: PreTrainedTokenizerBase) -> int:
    """Count tokens generated during evaluation."""

    total = 0
    for out in outputs:
        total += len(tokenizer.encode(out, add_special_tokens=False))
    return total
