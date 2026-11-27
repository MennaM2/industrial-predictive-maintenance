"""Thin MLflow wrapper: experiments are tracked when MLflow is installed and enabled,
and silently skipped otherwise (so unit tests and Colab runs never break)."""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.logging_setup import get_logger

logger = get_logger(__name__)


class RunLogger:
    """Logs to the active MLflow run, or does nothing when MLflow is unavailable."""

    def __init__(self, mlflow_module=None) -> None:
        self._mlflow = mlflow_module

    def log_params(self, params: dict) -> None:
        if self._mlflow:
            self._mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._mlflow:
            clean = {k: float(v) for k, v in metrics.items()
                     if isinstance(v, int | float) and not math.isnan(float(v))}
            self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Path) -> None:
        if self._mlflow and Path(path).exists():
            self._mlflow.log_artifact(str(path))


@contextmanager
def tracked_run(
    experiment: str, run_name: str, tracking_dir: Path, enabled: bool = True
) -> Iterator[RunLogger]:
    if not enabled:
        yield RunLogger(None)
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("MLflow not installed; experiment tracking disabled.")
        yield RunLogger(None)
        return
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        yield RunLogger(mlflow)
