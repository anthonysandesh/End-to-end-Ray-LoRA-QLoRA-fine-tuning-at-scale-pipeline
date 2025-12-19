"""Dataset loading utilities."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import datasets

from rlfp.utils.io import read_jsonl

logger = logging.getLogger(__name__)


def load_dataset(
    dataset_name: str | None,
    data_file: str | None,
    split: str = "train",
    limit: int | None = None,
) -> list[dict]:
    """Load dataset from Hugging Face hub or local JSONL."""

    if dataset_name:
        logger.info("Loading dataset %s split=%s", dataset_name, split)
        ds = datasets.load_dataset(dataset_name, split=split)
        if limit:
            ds = ds.select(range(min(len(ds), limit)))
        return ds.to_list()

    if not data_file:
        raise ValueError("Either dataset_name or data_file must be provided.")

    path = Path(data_file)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    rows = read_jsonl(path)
    return rows[:limit] if limit else rows


def format_record(row: dict[str, str]) -> dict[str, str]:
    """Normalize row keys to instruction/input/output expected by the training script."""

    if "instruction" in row and "output" in row:
        return {
            "instruction": row.get("instruction", ""),
            "input": row.get("input", ""),
            "output": row.get("output", row.get("response", "")),
        }
    if "prompt" in row and "response" in row:
        return {"instruction": row["prompt"], "input": "", "output": row["response"]}
    raise ValueError("Row must contain either (instruction, output) or (prompt, response).")


def iter_formatted(rows: Iterable[dict[str, str]]) -> Iterable[dict[str, str]]:
    for row in rows:
        yield format_record(row)
