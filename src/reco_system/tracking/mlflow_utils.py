"""Thin wrappers over the MLflow tracking API, driven by Settings."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import pandas as pd

from reco_system.config import Settings

EXPERIMENT_NAME = "reco-system"


def start_run(run_name: str, tags: dict[str, str] | None = None) -> str:
    """Start a new MLflow run under the `reco-system` experiment.

    Args:
        run_name: Human-readable name for the run.
        tags: Optional tags to set on the run, for filtering in the UI
            (e.g. `{"family": "neural"}`).

    Returns:
        The started run's `run_id`.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    run = mlflow.start_run(run_name=run_name, tags=tags)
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


def log_dataset(
    frame: pd.DataFrame, source: Path, name: str, context: str = "training"
) -> None:
    """Log the dataset a run was fitted on, as an MLflow dataset input.

    Populates the run's Datasets tab, tying each run to a digest of the
    data it saw — so a run stays interpretable even after the pipeline
    regenerates `data/processed/`.

    Args:
        frame: The data to log; MLflow records its schema and a digest,
            not the rows themselves.
        source: Path the data was read from, recorded as the dataset source.
        name: Dataset name shown in the MLflow UI.
        context: How the run used the data (e.g. "training", "eval").
    """
    dataset = mlflow.data.from_pandas(frame, source=str(source), name=name)
    mlflow.log_input(dataset, context=context)


def log_artifact(path: Path, artifact_path: str | None = None) -> None:
    """Log a file as an artifact of the currently active MLflow run.

    Args:
        path: Path to the file to upload.
        artifact_path: Optional destination subdirectory within the run's
            artifact store (e.g. "encoders").
    """
    mlflow.log_artifact(str(path), artifact_path=artifact_path)
