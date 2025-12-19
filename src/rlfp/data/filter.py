"""Filtering and deduplication logic."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable

from transformers import AutoTokenizer

from rlfp.utils.io import write_json, write_jsonl

logger = logging.getLogger(__name__)


def length_in_tokens(text: str, tokenizer: AutoTokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def filter_rows(
    rows: Iterable[dict[str, str]],
    tokenizer_name: str,
    min_prompt_tokens: int,
    max_prompt_tokens: int,
    min_response_tokens: int,
    max_response_tokens: int,
    dedup: bool = False,
    tokenizer: AutoTokenizer | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Filter rows by length and optionally deduplicate."""

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(tokenizer_name)
    kept: list[dict[str, str]] = []
    seen = set()
    stats = {"total": 0, "kept": 0, "removed_length": 0, "deduped": 0}

    for row in rows:
        stats["total"] += 1
        prompt = row.get("instruction") or row.get("prompt") or ""
        response = row.get("output") or row.get("response") or ""
        prompt_len = length_in_tokens(prompt, tokenizer)
        response_len = length_in_tokens(response, tokenizer)

        if not prompt.strip() or not response.strip():
            stats["removed_length"] += 1
            continue
        if not (min_prompt_tokens <= prompt_len <= max_prompt_tokens):
            stats["removed_length"] += 1
            continue
        if not (min_response_tokens <= response_len <= max_response_tokens):
            stats["removed_length"] += 1
            continue

        if dedup:
            digest = hashlib.sha256(f"{prompt}||{response}".encode()).hexdigest()
            if digest in seen:
                stats["deduped"] += 1
                continue
            seen.add(digest)

        kept.append(
            {
                "instruction": prompt,
                "input": row.get("input", ""),
                "output": response,
            }
        )
        stats["kept"] += 1

    return kept, stats


def persist_filtered_dataset(
    run_id: str,
    output_root: str,
    rows: list[dict[str, str]],
    stats: dict[str, int],
    config_snapshot: dict,
) -> dict[str, str]:
    """Write filtered dataset + stats to the artifact directory."""

    base_dir = f"{output_root}/{run_id}"
    filtered_path = f"{base_dir}/filtered.jsonl"
    stats_path = f"{base_dir}/stats.json"
    config_path = f"{base_dir}/config.yaml"
    write_jsonl(filtered_path, rows)
    write_json(stats_path, stats)
    from rlfp.utils.io import write_yaml

    write_yaml(config_path, config_snapshot)
    logger.info("Wrote filtered dataset to %s", filtered_path)
    return {
        "filtered_path": filtered_path,
        "stats_path": stats_path,
        "config_path": config_path,
    }
