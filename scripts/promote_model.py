"""Manual script: promote the latest embedding run to the MLflow Registry.

Run with: uv run python scripts/promote_model.py (or `make promote`).
Not part of dvc.yaml: promotion is a deliberate decision, not a pipeline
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
from reco_system.models.factory import NEURAL_MODEL_NAMES
from reco_system.tracking.leaderboard import (
    collect_metrics_by_model,
    format_table,
    metric_keys_from_config,
)
from reco_system.tracking.mlflow_utils import log_artifact, resume_run
from reco_system.tracking.promotion import compare_models

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# `format` drops the "INFO:__main__:" prefix, which otherwise lands on
# the first line of the comparison table and breaks its alignment.
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "reco-embedding-model"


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
            "Pipeline local (`make train`/`make compare`): rode `make "
            "promote` sem variável extra. Pipeline via Docker (`make "
            "docker-train`): suba a stack (`docker compose up -d mlflow`) "
            "e rode RECO_MLFLOW_TRACKING_URI=http://localhost:5000 make "
            "promote."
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


def _model_uri(client: MlflowClient, run_id: str) -> str:
    """Resolves the URI of the model logged by `run_id`.

    MLflow 3 stores models as first-class entities under `mlruns/models/`
    rather than as run artifacts, so `runs:/<id>/model` only resolves via
    a fallback that warns on every promotion. Addressing the logged model
    directly is the MLflow 3 way to say the same thing, quietly.

    Args:
        client: MLflow client pointed at the active tracking URI.
        run_id: The run whose logged model to address.

    Returns:
        A `models:/<model_id>` URI, or the legacy `runs:/<id>/model` if the
        run predates MLflow 3's logged-model entities.
    """
    logged = mlflow.search_logged_models(
        experiment_ids=[client.get_run(run_id).info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        max_results=1,
    )
    if logged.empty:
        return f"runs:/{run_id}/model"
    return f"models:/{logged.iloc[0].model_id}"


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
    version = mlflow.register_model(_model_uri(client, run_id), REGISTERED_MODEL_NAME)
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


def _build_comparison() -> dict:
    """Builds the cross-model comparison from the runs logged in MLflow.

    Called before anything is written to the Registry, so a comparison too
    thin to be meaningful aborts the promotion instead of producing a
    `promotion-comparison.json` where the only trained model "wins".

    Returns:
        The `compare_models` result for every model with a logged run.

    Raises:
        ValueError: If fewer than two models have a logged run.
    """
    return compare_models(collect_metrics_by_model(metric_keys_from_config()))


def _write_comparison(run_id: str, comparison: dict) -> None:
    comparison_path = (
        Settings().models_dir.parent / "docs" / "promotion-comparison.json"
    )
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(json.dumps(comparison, indent=2) + "\n")
    with resume_run(run_id):
        log_artifact(comparison_path)


def main() -> None:
    """Registers the latest embedding run and promotes it to Production."""
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()

    run_id = (settings.models_dir / "mlflow_run_id.txt").read_text().strip()
    _ensure_run_exists(client, run_id, settings.mlflow_tracking_uri)
    comparison = _build_comparison()

    version = _register_and_promote(client, run_id)
    logger.info("Promoted %s v%s to Production", REGISTERED_MODEL_NAME, version)

    logger.info("Promotion comparison:\n%s", format_table(comparison))
    _write_comparison(run_id, comparison)


if __name__ == "__main__":
    main()
