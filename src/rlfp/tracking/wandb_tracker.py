"""Weights & Biases tracker wrapper."""

from __future__ import annotations

from typing import Any

import wandb

from rlfp.config import TrackingConfig
from rlfp.tracking.mlflow_tracker import BaseTracker


class WandbTracker(BaseTracker):
    """Log params/metrics/artifacts to W&B."""

    def __init__(self, config: TrackingConfig, run_id: str):
        wandb.init(
            project=config.wandb_project or config.experiment_name,
            entity=config.wandb_entity,
            name=run_id,
            reinit=True,
        )

    def log_params(self, params: dict[str, Any]) -> None:
        wandb.config.update(params, allow_val_change=True)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        wandb.log(metrics)

    def log_artifact(self, path: str) -> None:
        artifact = wandb.Artifact(name="artifact", type="dataset")
        artifact.add_file(path)
        wandb.log_artifact(artifact)

    def finish(self) -> None:
        wandb.finish()
