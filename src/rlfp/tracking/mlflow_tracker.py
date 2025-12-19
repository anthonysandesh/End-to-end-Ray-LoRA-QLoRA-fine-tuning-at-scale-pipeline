"""MLflow-based tracker with graceful fallbacks."""

from __future__ import annotations

import logging
from typing import Any

from rlfp.config import TrackingConfig

logger = logging.getLogger(__name__)


class BaseTracker:
    """Minimal tracker interface used across the pipeline."""

    def log_params(self, params: dict[str, Any]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def log_metrics(self, metrics: dict[str, float]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def log_artifact(self, path: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def finish(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class NullTracker(BaseTracker):
    """No-op tracker for offline/local runs."""

    def log_params(self, params: dict[str, Any]) -> None:
        logger.debug("Skipping param logging (no tracker)")

    def log_metrics(self, metrics: dict[str, float]) -> None:
        logger.debug("Skipping metric logging (no tracker)")

    def log_artifact(self, path: str) -> None:
        logger.debug("Skipping artifact logging for %s", path)

    def finish(self) -> None:
        logger.debug("Finishing NullTracker")


class MLflowTracker(BaseTracker):
    """Wrapper around MLflow."""

    def __init__(self, config: TrackingConfig, run_id: str):
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.experiment_name)
        self._run = mlflow.start_run(run_name=run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        self.mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        self.mlflow.log_metrics(metrics)

    def log_artifact(self, path: str) -> None:
        self.mlflow.log_artifact(path)

    def finish(self) -> None:
        self.mlflow.end_run()


def init_tracker(config: TrackingConfig, run_id: str) -> BaseTracker:
    """Return a tracker instance based on the config backend."""

    if config.backend == "mlflow":
        try:
            return MLflowTracker(config, run_id)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Falling back to NullTracker: %s", exc)
            return NullTracker()
    if config.backend == "wandb":
        try:
            from rlfp.tracking.wandb_tracker import WandbTracker

            return WandbTracker(config, run_id)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Falling back to NullTracker: %s", exc)
            return NullTracker()
    return NullTracker()
