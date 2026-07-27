"""Thin wrappers over the MLflow tracking API, driven by Settings."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow

from reco_system.config import Settings

EXPERIMENT_NAME = "reco-system"


def start_run(run_name: str) -> str:
    """Start a new MLflow run under the `reco-system` experiment.

    Args:
        run_name: Human-readable name for the run.

    Returns:
        The started run's `run_id`.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    run = mlflow.start_run(run_name=run_name)
    return run.info.run_id


@contextmanager
def resume_run(run_id: str) -> Iterator[None]:
    """Resume an existing MLflow run to log further params/metrics.

    Ends the run (marks it finished) on context exit.

    Args:
        run_id: The `run_id` of a previously started run.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
    with mlflow.start_run(run_id=run_id):
        yield


def log_params(params: dict) -> None:
    """Log parameters to the currently active MLflow run.

    Args:
        params: Mapping of parameter name to value.
    """
    mlflow.log_params(params)


def log_metrics(metrics: dict, step: int | None = None) -> None:
    """Log metrics to the currently active MLflow run.

    Args:
        metrics: Mapping of metric name to numeric value.
        step: Optional step index (e.g. training epoch) to associate with
            these metrics, enabling a per-step series in the MLflow UI.
    """
    mlflow.log_metrics(metrics, step=step)


def log_artifact(path: Path, artifact_path: str | None = None) -> None:
    """Log a file as an artifact of the currently active MLflow run.

    Args:
        path: Path to the file to upload.
        artifact_path: Optional destination subdirectory within the run's
            artifact store (e.g. "encoders").
    """
    mlflow.log_artifact(str(path), artifact_path=artifact_path)
