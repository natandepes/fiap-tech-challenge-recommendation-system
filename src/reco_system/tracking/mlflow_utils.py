"""Thin wrappers over the MLflow tracking API, driven by Settings."""

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import pandas as pd

from reco_system.config import Settings

EXPERIMENT_NAME = "reco-system"

#: UserWarnings MLflow raises on every single `log_dataset` call. Neither
#: is actionable here, and neither can be avoided by passing different
#: arguments — both were verified to fire for every path form (relative,
#: absolute, `file://`). Muted narrowly, by message, so that any *other*
#: warning MLflow raises still surfaces.
_DATASET_LOGGING_NOISE = (
    # MLflow registers two identically-named `LocalArtifactDatasetSource`
    # classes (one for the empty URI scheme, one for `file`), so resolving
    # any local path reports it as ambiguous between a class and itself.
    "The specified dataset source can be interpreted in multiple ways",
    # Schema inference hints that integer columns cannot represent missing
    # values *when serving a model*. These columns are categorical indices
    # in a logged dataset, never a model signature, so the hint misfires.
    "Hint: Inferred schema contains integer column",
)


@contextmanager
def _silence_dataset_logging_noise() -> Iterator[None]:
    """Mutes the unactionable warnings MLflow raises when logging a dataset."""
    with warnings.catch_warnings():
        for message in _DATASET_LOGGING_NOISE:
            warnings.filterwarnings(
                "ignore", message=f"{message}.*", category=UserWarning
            )
        yield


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
    with _silence_dataset_logging_noise():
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
