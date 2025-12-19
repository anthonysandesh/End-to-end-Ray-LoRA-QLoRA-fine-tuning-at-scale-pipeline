#!/usr/bin/env python
"""Convenience wrapper for training."""

from __future__ import annotations

import argparse
from pathlib import Path

from rlfp.cli import train_command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_lora.yaml")
    parser.add_argument(
        "--override", action="append", help="Override config via dotted paths key=value"
    )
    args = parser.parse_args()
    train_command(config=Path(args.config), override=args.override)


if __name__ == "__main__":
    main()
