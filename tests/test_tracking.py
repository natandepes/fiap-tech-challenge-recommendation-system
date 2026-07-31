"""Tests for the MLflow tracking integration, against a local file store."""

import warnings

import mlflow
import pandas as pd

from reco_system.tracking.mlflow_utils import (
    log_artifact,
    log_dataset,
    log_metrics,
    log_params,
    resume_run,
    start_run,
)


def test_start_run_sets_the_run_name_and_tags(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")

    run_id = start_run("embedding_mlp-seed42", tags={"architecture": "embedding_mlp"})
    mlflow.end_run()

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    run = client.get_run(run_id)
    assert run.data.tags["mlflow.runName"] == "embedding_mlp-seed42"
    assert run.data.tags["architecture"] == "embedding_mlp"


def test_log_dataset_records_the_input_on_the_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")
    frame = pd.DataFrame({"user_idx": [1, 2], "item_idx": [3, 4]})

    run_id = start_run("test-run")
    log_dataset(frame, source=tmp_path / "train_encoded.npz", name="train-fold")
    mlflow.end_run()

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    inputs = client.get_run(run_id).inputs.dataset_inputs
    assert [entry.dataset.name for entry in inputs] == ["train-fold"]


def test_log_dataset_emits_no_warnings(tmp_path, monkeypatch) -> None:
    # MLflow raises two unactionable UserWarnings on every dataset log (an
    # ambiguous local source, and an integer-column serving hint). Both are
    # muted by message; this pins that, so a future MLflow whose wording
    # changes fails here instead of quietly reintroducing the noise.
    #
    # Scoped to UserWarning because that is the category the mute covers.
    # MLflow's own internals call the deprecated `codecs.open()`, which
    # Python 3.14 flags with a DeprecationWarning we cannot act on; letting
    # it fail this test would only tie it to the interpreter version.
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")
    frame = pd.DataFrame({"user_idx": [1, 2], "item_idx": [3, 4]})

    start_run("test-run")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        log_dataset(frame, source=tmp_path / "train.npz", name="train-fold")
    mlflow.end_run()

    user_warnings = [
        str(entry.message)
        for entry in caught
        if issubclass(entry.category, UserWarning)
    ]
    assert user_warnings == []


def test_start_run_and_log_params_writes_to_local_tracking_store(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")

    run_id = start_run("test-run")
    log_params({"model_name": "popularity"})
    log_metrics({"rmse": 1.5})
    mlflow.end_run()

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    run = client.get_run(run_id)
    assert run.data.params["model_name"] == "popularity"
    assert run.data.metrics["rmse"] == 1.5


def test_resume_run_continues_logging_to_the_same_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")

    run_id = start_run("test-run")
    log_params({"model_name": "random"})
    mlflow.end_run()

    with resume_run(run_id):
        log_metrics({"mae": 0.75})

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    run = client.get_run(run_id)
    assert run.data.params["model_name"] == "random"
    assert run.data.metrics["mae"] == 0.75


def test_log_metrics_accepts_a_step(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")

    run_id = start_run("test-run")
    log_metrics({"train_loss": 0.5}, step=3)
    log_metrics({"train_loss": 0.4}, step=4)
    mlflow.end_run()

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    history = client.get_metric_history(run_id, "train_loss")
    assert {entry.step for entry in history} == {3, 4}


def test_log_artifact_accepts_a_subdirectory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECO_MLFLOW_TRACKING_URI", f"file://{tmp_path}")
    artifact_file = tmp_path / "encoders.pkl"
    artifact_file.write_bytes(b"fake")

    run_id = start_run("test-run")
    log_artifact(artifact_file, artifact_path="encoders")
    mlflow.end_run()

    client = mlflow.tracking.MlflowClient(tracking_uri=f"file://{tmp_path}")
    artifact_paths = {a.path for a in client.list_artifacts(run_id, path="encoders")}
    assert "encoders/encoders.pkl" in artifact_paths
