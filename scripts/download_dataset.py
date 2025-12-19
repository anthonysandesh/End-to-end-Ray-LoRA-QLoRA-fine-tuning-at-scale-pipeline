#!/usr/bin/env python
"""Thin wrapper to run data ingestion from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from rlfp.cli import ingest_command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_lora.yaml")
    parser.add_argument(
        "--override",
        action="append",
        help="Override config via dotted paths (e.g., data.limit=100)",
    )
    args = parser.parse_args()
    ingest_command(config=Path(args.config), override=args.override)


if __name__ == "__main__":
    main()
