"""Shared lightweight schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Record:
    """Single prompt/response pair."""

    instruction: str
    output: str
    input: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"instruction": self.instruction, "input": self.input, "output": self.output}
