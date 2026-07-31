"""DVC stage: evaluate the trained model and log metrics to MLflow.

Run with: uv run python scripts/evaluate_stage.py
"""

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import yaml

from reco_system.config import Settings
from reco_system.evaluation.metrics import regression_metrics
from reco_system.evaluation.ranking import ranking_metrics
from reco_system.features.pipeline import FittedEncoders
from reco_system.models.base import RecommenderModel
from reco_system.tracking.mlflow_utils import (
    log_artifact,
    log_metrics,
    log_params,
    resume_run,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#: DVC-tracked metrics file (`metrics:` in dvc.yaml), also logged as an
#: artifact of the run that produced it.
METRICS_PATH = Path("metrics.json")


def _load_config() -> dict:
    """Reads and parses `configs/evaluate.yaml`."""
    with open("configs/evaluate.yaml") as config_file:
        return yaml.safe_load(config_file)


def _load_artifacts(settings: Settings) -> tuple[RecommenderModel, FittedEncoders]:
    """Unpickles the trained model and fitted encoders.

    Args:
        settings: App settings, for locating `models_dir`.

    Returns:
        Tuple `(model, encoders)`.
    """
    with open(settings.models_dir / "model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open(settings.models_dir / "encoders.pkl", "rb") as encoders_file:
        encoders = pickle.load(encoders_file)
    return model, encoders


def _load_datasets(settings: Settings) -> tuple[dict, dict]:
    """Loads the encoded train/test splits produced by `feature_eng`.

    Args:
        settings: App settings, for locating `data_dir`.

    Returns:
        Tuple `(train_data, test_data)`, each a dict-like `NpzFile`.
    """
    train_data = np.load(settings.data_dir / "processed" / "train_encoded.npz")
    test_data = np.load(settings.data_dir / "processed" / "test_encoded.npz")
    return train_data, test_data


def _load_inputs(
    settings: Settings,
) -> tuple[RecommenderModel, FittedEncoders, dict, dict, str, dict]:
    """Loads every input needed to evaluate the trained model.

    Args:
        settings: App settings, for locating `models_dir`/`data_dir`.

    Returns:
        Tuple `(model, encoders, train_data, test_data, run_id, eval_config)`.
    """
    model, encoders = _load_artifacts(settings)
    train_data, test_data = _load_datasets(settings)
    run_id = (settings.models_dir / "mlflow_run_id.txt").read_text().strip()
    eval_config = _load_config()
    return model, encoders, train_data, test_data, run_id, eval_config


def _compute_regression_metrics(
    model: RecommenderModel, test_data: dict, encoders: FittedEncoders
) -> dict[str, float]:
    """Computes RMSE/MAE on the desnormalized rating scale.

    Args:
        model: The fitted model to score.
        test_data: Dict with `"user_ids"`/`"item_ids"`/`"ratings"` (encoded
            indices, normalized ratings) from the test fold.
        encoders: Fitted encoders, for desnormalizing ratings/predictions.

    Returns:
        Dict with keys `"rmse"`, `"mae"`, on the original rating scale.
    """
    predictions = model.predict(test_data["user_ids"], test_data["item_ids"])
    true_ratings = encoders.rating_scaler.inverse_transform(test_data["ratings"])
    denorm_predictions = encoders.rating_scaler.inverse_transform(predictions)
    return regression_metrics(true_ratings, denorm_predictions)


def _compute_ranking_metrics(
    model: RecommenderModel,
    train_data: dict,
    test_data: dict,
    encoders: FittedEncoders,
    eval_config: dict,
) -> dict[str, float]:
    """Computes HR@K/NDCG@K/MAP@K via negative sampling.

    Args:
        model: The fitted model to score.
        train_data: Dict with `"user_ids"`/`"item_ids"` from the train fold.
        test_data: Dict with `"user_ids"`/`"item_ids"`/`"ratings"` from the
            test fold.
        encoders: Fitted encoders, for the relevance threshold/item catalog.
        eval_config: Parsed `configs/evaluate.yaml`.

    Returns:
        Dict with keys `"hr@10"`, `"ndcg@10"`, `"map@10"`.
    """
    relevance_threshold = encoders.rating_scaler.transform(np.array([4.0]))[0]
    item_catalog = encoders.item_encoder.known_indices()
    return ranking_metrics(
        model,
        {"user_ids": train_data["user_ids"], "item_ids": train_data["item_ids"]},
        {
            "user_ids": test_data["user_ids"],
            "item_ids": test_data["item_ids"],
            "ratings": test_data["ratings"],
        },
        item_catalog,
        relevance_threshold=relevance_threshold,
        k=eval_config["k"],
        n_negatives=eval_config["n_negatives"],
        seed=eval_config["seed"],
    )


def _mlflow_safe_name(metric_name: str) -> str:
    """Rewrites a metric name to satisfy MLflow's allowed character set.

    MLflow metric names may not contain `@` (used in `hr@10`, `ndcg@10`,
    `map@10`), so those are logged to MLflow as `hr_at_10` etc. The
    `metrics.json` file keeps the original `@` keys untouched.
    """
    return metric_name.replace("@", "_at_")


def _log_and_save(metrics: dict[str, float], eval_config: dict, run_id: str) -> None:
    """Logs metrics/params to MLflow and writes `metrics.json`.

    Args:
        metrics: The computed regression + ranking metrics.
        eval_config: Parsed `configs/evaluate.yaml`, logged as run params.
        run_id: The training run's MLflow `run_id` to resume and log into.
    """
    # The trailing newline is not cosmetic: pre-commit's `end-of-file-fixer`
    # appends one at commit time, and a file DVC hashed without it would be
    # committed already out of sync with `dvc.lock`.
    with open(METRICS_PATH, "w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
        metrics_file.write("\n")

    mlflow_metrics = {_mlflow_safe_name(name): value for name, value in metrics.items()}
    with resume_run(run_id):
        log_metrics(mlflow_metrics)
        log_params(eval_config)
        # The `@`-keyed file, alongside the `_at_`-keyed MLflow metrics, so
        # each run carries its own metrics exactly as DVC reports them.
        log_artifact(METRICS_PATH)


def main() -> None:
    """Evaluates the trained model with regression + ranking metrics."""
    settings = Settings()
    model, encoders, train_data, test_data, run_id, eval_config = _load_inputs(settings)

    metrics = _compute_regression_metrics(model, test_data, encoders)
    metrics.update(
        _compute_ranking_metrics(model, train_data, test_data, encoders, eval_config)
    )

    _log_and_save(metrics, eval_config, run_id)
    logger.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    main()
