"""I/O helpers for artifacts and config snapshots."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def snapshot_config(config: dict[str, Any], output_dir: str | Path) -> None:
    ensure_dir(output_dir)
    write_yaml(Path(output_dir) / "config.yaml", config)


def artifact_path(root: str, run_id: str, *parts: str) -> Path:
    base = Path(root) / run_id
    return ensure_dir(base) / Path(*parts)


def env_or_default(name: str, default: Any) -> Any:
    return os.environ.get(name, default)
