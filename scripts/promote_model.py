"""Manual script: promote the latest embedding run to the MLflow Registry.

Run with: uv run python scripts/promote_model.py (or `make promote`).
Not part of dvc.yaml — promotion is a deliberate decision, not a pipeline
side effect. See README for the two valid tracking-URI flows (local vs.
Docker Compose).
"""

import json
import logging
import os

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from reco_system.config import Settings
from reco_system.tracking.mlflow_utils import log_artifact, resume_run
from reco_system.tracking.promotion import compare_models

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "reco-embedding-model"
BASELINE_MODEL_NAMES = ["popularity", "random", "svd_nmf"]
METRIC_KEYS = ("rmse", "mae", "hr@10", "ndcg@10", "map@10")


def _ensure_run_exists(client: MlflowClient, run_id: str, tracking_uri: str) -> None:
    try:
        client.get_run(run_id)
    except MlflowException as error:
        raise RuntimeError(
            f"Run '{run_id}' not found at tracking URI '{tracking_uri}'. "
            "Pipeline local (`make train`): rode `make promote` sem "
            "variável extra. Pipeline via Docker (`make docker-train`): "
            "suba a stack (`docker compose up -d mlflow`) e rode "
            "RECO_MLFLOW_TRACKING_URI=http://localhost:5000 make promote."
        ) from error


def _register_and_promote(client: MlflowClient, run_id: str) -> str:
    model_uri = f"runs:/{run_id}/model"
    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.transition_model_version_stage(
        REGISTERED_MODEL_NAME, version.version, "Staging"
    )
    client.transition_model_version_stage(
        REGISTERED_MODEL_NAME, version.version, "Production"
    )
    return version.version


def _mlflow_safe_name(metric_name: str) -> str:
    """Rewrites a metric name to match how `evaluate_stage.py` logged it.

    MLflow metric names may not contain `@` (used in `hr@10`, `ndcg@10`,
    `map@10`), so `evaluate_stage.py` logs those as `hr_at_10` etc. This
    mirrors that same rewrite so lookups hit the right MLflow column.
    """
    return metric_name.replace("@", "_at_")


def _load_run_metrics(model_name: str) -> dict[str, float] | None:
    runs = mlflow.search_runs(
        experiment_names=["reco-system"],
        filter_string=f"params.model_name = '{model_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None
    row = runs.iloc[0]
    return {
        metric: row[f"metrics.{_mlflow_safe_name(metric)}"] for metric in METRIC_KEYS
    }


def _collect_metrics_by_model() -> dict[str, dict[str, float]]:
    metrics_by_model = {"embedding": _load_run_metrics("embedding")}
    for baseline_name in BASELINE_MODEL_NAMES:
        baseline_metrics = _load_run_metrics(baseline_name)
        if baseline_metrics is not None:
            metrics_by_model[baseline_name] = baseline_metrics
    return metrics_by_model


def _write_comparison(run_id: str, comparison: dict) -> None:
    comparison_path = (
        Settings().models_dir.parent / "docs" / "promotion-comparison.json"
    )
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(json.dumps(comparison, indent=2))
    with resume_run(run_id):
        log_artifact(comparison_path)


def main() -> None:
    """Registers the latest embedding run and promotes it to Production."""
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()

    run_id = (settings.models_dir / "mlflow_run_id.txt").read_text().strip()
    _ensure_run_exists(client, run_id, settings.mlflow_tracking_uri)

    version = _register_and_promote(client, run_id)
    logger.info("Promoted %s v%s to Production", REGISTERED_MODEL_NAME, version)

    comparison = compare_models(_collect_metrics_by_model())
    logger.info("Promotion comparison: %s", comparison)
    _write_comparison(run_id, comparison)


if __name__ == "__main__":
    main()
