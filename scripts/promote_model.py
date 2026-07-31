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
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from reco_system.config import Settings
from reco_system.models.factory import NEURAL_MODEL_NAMES
from reco_system.tracking.mlflow_utils import log_artifact, resume_run
from reco_system.tracking.promotion import compare_models

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "reco-embedding-model"
BASELINE_MODEL_NAMES = ["popularity", "random", "svd_nmf"]
#: Every model the promotion comparison reports on: both embedding-based
#: architectures plus the scikit-learn baselines. Models with no logged run
#: are skipped rather than failing the comparison.
COMPARISON_MODEL_NAMES = [*NEURAL_MODEL_NAMES, *BASELINE_MODEL_NAMES]


def _load_evaluate_config() -> dict:
    """Reads and parses `configs/evaluate.yaml`."""
    with open("configs/evaluate.yaml") as config_file:
        return yaml.safe_load(config_file)


def _metric_keys(k: int) -> tuple[str, ...]:
    """Builds the metric-key tuple for the configured ranking cutoff `k`.

    Args:
        k: The ranking cutoff from `configs/evaluate.yaml`, matching what
            `evaluate_stage.py` used to compute/log `hr@{k}`/`ndcg@{k}`/
            `map@{k}`.

    Returns:
        Tuple `("rmse", "mae", f"hr@{k}", f"ndcg@{k}", f"map@{k}")`.
    """
    return ("rmse", "mae", f"hr@{k}", f"ndcg@{k}", f"map@{k}")


def _ensure_run_exists(client: MlflowClient, run_id: str, tracking_uri: str) -> None:
    """Validates that `run_id` exists and is an `embedding` run.

    Args:
        client: MLflow client pointed at `tracking_uri`.
        run_id: The run to validate, read from `models/mlflow_run_id.txt`.
        tracking_uri: The active MLflow tracking URI, for error messages.

    Raises:
        RuntimeError: If the run doesn't exist, or exists but its
            `model_name` param is not one of `NEURAL_MODEL_NAMES`.
    """
    try:
        run = client.get_run(run_id)
    except MlflowException as error:
        raise RuntimeError(
            f"Run '{run_id}' not found at tracking URI '{tracking_uri}'. "
            "Pipeline local (`make train`): rode `make promote` sem "
            "variável extra. Pipeline via Docker (`make docker-train`): "
            "suba a stack (`docker compose up -d mlflow`) e rode "
            "RECO_MLFLOW_TRACKING_URI=http://localhost:5000 make promote."
        ) from error

    model_name = run.data.params.get("model_name")
    if model_name not in NEURAL_MODEL_NAMES:
        known = " or ".join(NEURAL_MODEL_NAMES)
        raise RuntimeError(
            f"Run '{run_id}' has model_name='{model_name}', which is not an "
            f"embedding-based architecture. Only {known} can be promoted. "
            f"Set `model_name` to one of them in `configs/train.yaml` and "
            "re-run `dvc repro` before `make promote`."
        )


def _register_and_promote(client: MlflowClient, run_id: str) -> str:
    """Registers `run_id`'s model and walks it through Staging to Production.

    `archive_existing_versions` is set on the Production transition so the
    registry keeps exactly one version in Production: promoting a new
    architecture archives the previous one instead of leaving both live.

    Args:
        client: MLflow client pointed at the active tracking URI.
        run_id: The embedding-based run whose model to register.

    Returns:
        The new registered version number.
    """
    model_uri = f"runs:/{run_id}/model"
    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.transition_model_version_stage(
        REGISTERED_MODEL_NAME, version.version, "Staging"
    )
    client.transition_model_version_stage(
        REGISTERED_MODEL_NAME,
        version.version,
        "Production",
        archive_existing_versions=True,
    )
    return version.version


def _mlflow_safe_name(metric_name: str) -> str:
    """Rewrites a metric name to match how `evaluate_stage.py` logged it.

    MLflow metric names may not contain `@` (used in `hr@10`, `ndcg@10`,
    `map@10`), so `evaluate_stage.py` logs those as `hr_at_10` etc. This
    mirrors that same rewrite so lookups hit the right MLflow column.
    """
    return metric_name.replace("@", "_at_")


def _load_run_metrics(
    model_name: str, metric_keys: tuple[str, ...]
) -> dict[str, float] | None:
    """Fetches the most recent run's metrics for a given `model_name`.

    Args:
        model_name: The `model_name` param to filter runs by (e.g.
            `"embedding"`, `"popularity"`).
        metric_keys: Metric keys to fetch, as produced by `_metric_keys(k)`.

    Returns:
        Dict of metric -> value, or `None` if no matching run exists.
    """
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
        metric: row[f"metrics.{_mlflow_safe_name(metric)}"] for metric in metric_keys
    }


def _collect_metrics_by_model(
    metric_keys: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Collects the latest run's metrics for every model in the comparison.

    Args:
        metric_keys: Metric keys to fetch, as produced by `_metric_keys(k)`.

    Returns:
        Mapping of model_name -> metric dict, for every model that has a
        logged run.
    """
    metrics_by_model = {}
    for model_name in COMPARISON_MODEL_NAMES:
        model_metrics = _load_run_metrics(model_name, metric_keys)
        if model_metrics is not None:
            metrics_by_model[model_name] = model_metrics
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

    metric_keys = _metric_keys(_load_evaluate_config()["k"])
    comparison = compare_models(_collect_metrics_by_model(metric_keys))
    logger.info("Promotion comparison: %s", comparison)
    _write_comparison(run_id, comparison)


if __name__ == "__main__":
    main()
