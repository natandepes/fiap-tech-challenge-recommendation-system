"""DVC stage: fit the configured model and log it to MLflow.

Run with: uv run python scripts/train_stage.py
"""

import logging
import pickle
import random
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature

from reco_system.config import Settings
from reco_system.models.factory import (
    NEURAL_MODEL_NAMES,
    SERVABLE_MODEL_NAMES,
    ModelFactory,
    build_model_kwargs,
)
from reco_system.models.serving import BaselineServingModel, EmbeddingServingNet
from reco_system.tracking.mlflow_utils import (
    log_artifact,
    log_dataset,
    log_metrics,
    log_params,
    start_run,
)
from reco_system.training.split import split_validation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_train_fold(model_name: str, config: dict, data: np.lib.npyio.NpzFile):
    if model_name not in NEURAL_MODEL_NAMES:
        return data["user_ids"], data["item_ids"], data["ratings"], None
    train_u, train_i, train_r, val_u, val_i, val_r = split_validation(
        data["user_ids"],
        data["item_ids"],
        data["ratings"],
        val_fraction=config["val_fraction"],
        seed=config["seed"],
    )
    return train_u, train_i, train_r, (val_u, val_i, val_r)


def _train_dataset_path(settings: Settings) -> Path:
    """Returns the encoded training fold written by the `feature_eng` stage."""
    return settings.data_dir / "processed" / "train_encoded.npz"


def _run_name(model_name: str, seed: int) -> str:
    """Builds the MLflow run name, e.g. `embedding_mlp-seed42`.

    Every run used to be named `train`, which made the MLflow UI a wall of
    identical rows; the name now says which architecture ran and under
    which seed.
    """
    return f"{model_name}-seed{seed}"


def _run_tags(model_name: str) -> dict[str, str]:
    """Builds the run tags used to filter the experiment in the MLflow UI.

    Args:
        model_name: One of the 5 registered model names.

    Returns:
        The `architecture` and `family` tags, the latter separating the
        PyTorch architectures from the scikit-learn baselines.
    """
    family = "neural" if model_name in NEURAL_MODEL_NAMES else "baseline"
    return {"architecture": model_name, "family": family}


def _log_training_dataset(
    source: Path, train_data: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> None:
    """Links the run to the exact training fold the model was fitted on.

    Args:
        source: Path to the encoded `.npz` the fold was read from.
        train_data: `(train_user_ids, train_item_ids, train_ratings)`, i.e.
            the fold after the validation split, which is what the model saw.
    """
    frame = pd.DataFrame(
        {
            "user_idx": train_data[0],
            "item_idx": train_data[1],
            "rating": train_data[2],
        }
    )
    log_dataset(frame, source=source, name="movielens-train-encoded")


def _load_encoders(settings: Settings) -> tuple[Path, object]:
    """Loads the fitted encoders pickled by the `feature_eng` stage.

    Args:
        settings: App settings, for locating `models_dir`.

    Returns:
        Tuple of `(encoders_path, encoders)`.
    """
    encoders_path = settings.models_dir / "encoders.pkl"
    with open(encoders_path, "rb") as encoders_file:
        encoders = pickle.load(encoders_file)
    return encoders_path, encoders


def _persist_model(settings: Settings, model: object) -> Path:
    """Pickles the fitted model to `models/model.pkl`.

    Args:
        settings: App settings, for locating `models_dir`.
        model: The fitted model to persist.

    Returns:
        Path to the written pickle file.
    """
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = settings.models_dir / "model.pkl"
    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)
    return model_path


def _log_training_history(history: dict) -> None:
    """Logs per-epoch train/val loss as an MLflow step series.

    Args:
        history: `EmbeddingMFModel.training_history` dict.
    """
    for epoch, train_loss in enumerate(history["train_loss"]):
        epoch_metrics = {"train_loss": train_loss}
        if history["val_loss"]:
            epoch_metrics["val_loss"] = history["val_loss"][epoch]
        log_metrics(epoch_metrics, step=epoch)


def _scoring_example(model, train_user_ids, train_item_ids) -> tuple:
    """Builds the input example and signature shared by every logged model.

    A (batch, 2) array of index pairs, not a dict: MLflow's PyTorch flavor
    serves a module with a single tensor, so the example matches what a
    real scoring request looks like. The baselines reuse the same shape so
    all five logged models answer the same payload.

    Args:
        model: The fitted model, called to infer the output schema.
        train_user_ids: Train user indices, for the example rows.
        train_item_ids: Train item indices, for the example rows.

    Returns:
        Tuple `(example, signature)`.
    """
    example = np.stack([train_user_ids[:5], train_item_ids[:5]], axis=1).astype(
        np.int64
    )
    predictions = model.predict(train_user_ids[:5], train_item_ids[:5])
    return example, infer_signature(example, predictions)


def _log_baseline_run(model, train_user_ids, train_item_ids) -> None:
    """Logs a fitted baseline in `SERVABLE_MODEL_NAMES` as a `pyfunc` model.

    These baselines have no MLflow flavor of their own, so without this
    they reach the tracking server as a bare `model.pkl` artifact:
    recoverable only with the `reco_system` package on hand, and with no
    recorded signature or environment. `pyfunc` makes each one's metrics
    reproducible from the run alone.

    Args:
        model: The fitted baseline to log.
        train_user_ids: Train user indices, for the input example.
        train_item_ids: Train item indices, for the input example.
    """
    example, signature = _scoring_example(model, train_user_ids, train_item_ids)
    mlflow.pyfunc.log_model(
        name="model",
        python_model=BaselineServingModel(model),
        signature=signature,
        input_example=example,
    )


def _log_embedding_run(model, train_user_ids, train_item_ids) -> None:
    example, signature = _scoring_example(model, train_user_ids, train_item_ids)
    mlflow.pytorch.log_model(
        EmbeddingServingNet(model.net),
        name="model",
        serialization_format="pickle",
        signature=signature,
        input_example=example,
    )
    history = model.training_history
    _log_training_history(history)
    log_params(
        {
            "best_epoch": history["best_epoch"],
            "epochs_ran": history["epochs_ran"],
            "early_stopped": history["early_stopped"],
        }
    )


def _build_fit_kwargs(val_data: tuple | None) -> dict:
    """Maps the optional validation fold to `model.fit()` kwargs.

    Args:
        val_data: `(val_user_ids, val_item_ids, val_ratings)` or `None`.

    Returns:
        Empty dict if there is no validation fold, else the `val_*` kwargs.
    """
    if val_data is None:
        return {}
    return {
        "val_user_ids": val_data[0],
        "val_item_ids": val_data[1],
        "val_ratings": val_data[2],
    }


def _load_config() -> dict:
    """Reads and parses `configs/train.yaml`."""
    with open("configs/train.yaml") as config_file:
        return yaml.safe_load(config_file)


def _seed_everything(seed: int) -> None:
    """Seeds the RNGs used by data shuffling/splitting for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)


def _prepare_training_data(settings: Settings, model_name: str, config: dict) -> tuple:
    """Loads encoded train data, encoders, and the train/val fold + fit kwargs.

    Args:
        settings: App settings, for locating `data_dir`/`models_dir`.
        model_name: One of the 5 registered model names.
        config: Parsed `configs/train.yaml`.

    Returns:
        Tuple `(train_data, fit_kwargs, encoders_path, encoders)`, where
        `train_data` is `(train_user_ids, train_item_ids, train_ratings)`.
    """
    data = np.load(_train_dataset_path(settings))
    encoders_path, encoders = _load_encoders(settings)
    train_user, train_item, train_rating, val_data = _load_train_fold(
        model_name, config, data
    )
    fit_kwargs = _build_fit_kwargs(val_data)
    train_data = (train_user, train_item, train_rating)
    return train_data, fit_kwargs, encoders_path, encoders


def _fit_model(
    model_name: str,
    config: dict,
    encoders: object,
    train_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    fit_kwargs: dict,
) -> tuple[object, dict]:
    """Builds and fits the configured model.

    Args:
        model_name: One of the 5 registered model names.
        config: Parsed `configs/train.yaml`.
        encoders: Fitted encoders, for embedding-table sizing.
        train_data: `(train_user_ids, train_item_ids, train_ratings)`.
        fit_kwargs: Extra `model.fit()` kwargs (e.g. the validation fold).

    Returns:
        Tuple `(fitted_model, model_kwargs)`.
    """
    model_kwargs = build_model_kwargs(model_name, config, encoders)
    model = ModelFactory.create(model_name, **model_kwargs)
    model.fit(*train_data, **fit_kwargs)
    return model, model_kwargs


def _log_run(
    settings: Settings,
    model_name: str,
    seed: int,
    model_kwargs: dict,
    model: object,
    paths: tuple[Path, Path],
    train_data: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> str:
    """Starts an MLflow run and logs params/artifacts for the fitted model.

    Args:
        settings: App settings, for locating `models_dir`.
        model_name: One of the 5 registered model names.
        seed: The RNG seed used for this run.
        model_kwargs: Kwargs the model was constructed with.
        model: The fitted model.
        paths: `(model_path, encoders_path)`.
        train_data: `(train_user_ids, train_item_ids, train_ratings)`, for
            the embedding input example.

    Returns:
        The started run's `run_id`.
    """
    model_path, encoders_path = paths
    run_id = start_run(_run_name(model_name, seed), tags=_run_tags(model_name))
    log_params({"model_name": model_name, "seed": seed, **model_kwargs})
    _log_training_dataset(_train_dataset_path(settings), train_data)
    log_artifact(model_path)
    # Every run carries the encoders, not just the neural ones: without
    # them a pickled model's integer indices cannot be mapped back to
    # user/movie ids, so a baseline run would not be self-contained.
    log_artifact(encoders_path, artifact_path="encoders")
    if model_name in NEURAL_MODEL_NAMES:
        _log_embedding_run(model, *train_data[:2])
    elif model_name in SERVABLE_MODEL_NAMES:
        _log_baseline_run(model, *train_data[:2])
    (settings.models_dir / "mlflow_run_id.txt").write_text(run_id)
    return run_id


def main() -> None:
    """Fits the configured model on encoded train data and logs it to MLflow."""
    settings = Settings()
    config = _load_config()
    model_name, seed = config["model_name"], config["seed"]
    _seed_everything(seed)

    train_data, fit_kwargs, encoders_path, encoders = _prepare_training_data(
        settings, model_name, config
    )
    model, model_kwargs = _fit_model(
        model_name, config, encoders, train_data, fit_kwargs
    )
    model_path = _persist_model(settings, model)
    paths = (model_path, encoders_path)

    run_id = _log_run(
        settings, model_name, seed, model_kwargs, model, paths, train_data
    )
    logger.info("Trained %s (seed=%d), mlflow run_id=%s", model_name, seed, run_id)


if __name__ == "__main__":
    main()
