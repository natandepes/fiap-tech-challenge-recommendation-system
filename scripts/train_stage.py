"""DVC stage: fit the configured model and log it to MLflow.

Run with: uv run python scripts/train_stage.py
"""

import logging
import pickle
import random

import mlflow
import numpy as np
import yaml
from mlflow.models import infer_signature

from reco_system.config import Settings
from reco_system.models.factory import ModelFactory, build_model_kwargs
from reco_system.tracking.mlflow_utils import (
    log_artifact,
    log_metrics,
    log_params,
    start_run,
)
from reco_system.training.split import split_validation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _load_train_fold(model_name: str, config: dict, data: np.lib.npyio.NpzFile):
    if model_name != "embedding":
        return data["user_ids"], data["item_ids"], data["ratings"], None
    train_u, train_i, train_r, val_u, val_i, val_r = split_validation(
        data["user_ids"],
        data["item_ids"],
        data["ratings"],
        val_fraction=config["val_fraction"],
        seed=config["seed"],
    )
    return train_u, train_i, train_r, (val_u, val_i, val_r)


def _log_embedding_run(model, encoders_path, train_user_ids, train_item_ids) -> None:
    example = {"user_idx": train_user_ids[:5], "item_idx": train_item_ids[:5]}
    signature = infer_signature(example, model.predict(*example.values()))
    mlflow.pytorch.log_model(
        model.net,
        name="model",
        serialization_format="pickle",
        signature=signature,
        input_example=example,
    )
    log_artifact(encoders_path, artifact_path="encoders")
    history = model.training_history
    for epoch, train_loss in enumerate(history["train_loss"]):
        epoch_metrics = {"train_loss": train_loss}
        if history["val_loss"]:
            epoch_metrics["val_loss"] = history["val_loss"][epoch]
        log_metrics(epoch_metrics, step=epoch)
    log_params(
        {
            "best_epoch": history["best_epoch"],
            "epochs_ran": history["epochs_ran"],
            "early_stopped": history["early_stopped"],
        }
    )


def main() -> None:
    """Fits the configured model on encoded train data and logs it to MLflow."""
    settings = Settings()
    with open("configs/train.yaml") as config_file:
        config = yaml.safe_load(config_file)
    model_name, seed = config["model_name"], config["seed"]

    np.random.seed(seed)
    random.seed(seed)

    data = np.load(settings.data_dir / "processed" / "train_encoded.npz")
    encoders_path = settings.models_dir / "encoders.pkl"
    with open(encoders_path, "rb") as encoders_file:
        encoders = pickle.load(encoders_file)

    train_user, train_item, train_rating, val_data = _load_train_fold(
        model_name, config, data
    )
    fit_kwargs = {}
    if val_data is not None:
        fit_kwargs = {
            "val_user_ids": val_data[0],
            "val_item_ids": val_data[1],
            "val_ratings": val_data[2],
        }

    model_kwargs = build_model_kwargs(model_name, config, encoders)
    model = ModelFactory.create(model_name, **model_kwargs)
    model.fit(train_user, train_item, train_rating, **fit_kwargs)

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = settings.models_dir / "model.pkl"
    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)

    run_id = start_run("train")
    log_params({"model_name": model_name, "seed": seed, **model_kwargs})
    log_artifact(model_path)
    if model_name == "embedding":
        _log_embedding_run(model, encoders_path, train_user, train_item)
    (settings.models_dir / "mlflow_run_id.txt").write_text(run_id)

    logger.info("Trained %s (seed=%d), mlflow run_id=%s", model_name, seed, run_id)


if __name__ == "__main__":
    main()
