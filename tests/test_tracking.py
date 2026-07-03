"""Tests for the MLflow tracking integration, against a local file store."""

import mlflow

from reco_system.tracking.mlflow_utils import (
    log_metrics,
    log_params,
    resume_run,
    start_run,
)


def test_start_run_and_log_params_writes_to_local_tracking_store(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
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
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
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
