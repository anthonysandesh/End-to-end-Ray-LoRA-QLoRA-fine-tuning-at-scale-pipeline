"""Cost tracking utilities."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rlfp.config import CostConfig
from rlfp.utils.io import ensure_dir


@dataclass
class CostReport:
    gpu_hours: float
    estimated_gpu_cost_usd: float
    train_tokens: int
    eval_tokens: int
    total_estimated_cost_usd: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: str | Path) -> None:
        ensure_dir(Path(path).parent)
        Path(path).write_text(self.to_json(), encoding="utf-8")


class CostTracker:
    """Track GPU time and token counts."""

    def __init__(self, config: CostConfig, num_gpus: int):
        self.config = config
        self.num_gpus = num_gpus
        self._start = None
        self.train_tokens = 0
        self.eval_tokens = 0

    def start(self) -> None:
        self._start = time.time()

    def stop(self) -> float:
        if self._start is None:
            return 0.0
        duration = time.time() - self._start
        self._start = None
        return duration

    def record_train_tokens(self, tokens: int) -> None:
        self.train_tokens += tokens

    def record_eval_tokens(self, tokens: int) -> None:
        self.eval_tokens += tokens

    def build_report(self, wall_time_seconds: float) -> CostReport:
        gpu_hours = (wall_time_seconds / 3600.0) * max(self.num_gpus, 0)
        rate = self.config.gpu_hourly_rate()
        estimated_gpu_cost = gpu_hours * rate
        total_cost = estimated_gpu_cost
        return CostReport(
            gpu_hours=gpu_hours,
            estimated_gpu_cost_usd=round(estimated_gpu_cost, 4),
            train_tokens=self.train_tokens,
            eval_tokens=self.eval_tokens,
            total_estimated_cost_usd=round(total_cost, 4),
        )


def save_cost_report(report: CostReport, run_id: str, root: str = "artifacts") -> str:
    path = Path(root) / "costs" / run_id / "cost_report.json"
    report.save(path)
    return str(path)
