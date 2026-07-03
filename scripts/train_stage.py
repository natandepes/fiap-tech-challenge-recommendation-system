"""DVC stage: fit the configured baseline model and log it to MLflow.

Run with: uv run python scripts/train_stage.py
"""

import logging
import pickle
import random

import numpy as np
import yaml

from reco_system.config import Settings
from reco_system.models.factory import ModelFactory
from reco_system.tracking.mlflow_utils import log_artifact, log_params, start_run

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    """Fit the configured model on encoded train data and log it to MLflow."""
    settings = Settings()
    with open("configs/train.yaml") as config_file:
        config = yaml.safe_load(config_file)
    model_name, seed = config["model_name"], config["seed"]

    np.random.seed(seed)
    random.seed(seed)

    data = np.load(settings.data_dir / "processed" / "train_encoded.npz")
    model_kwargs = {"seed": seed} if model_name == "random" else {}
    model = ModelFactory.create(model_name, **model_kwargs)
    model.fit(data["user_ids"], data["item_ids"], data["ratings"])

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = settings.models_dir / "model.pkl"
    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)

    run_id = start_run("train")
    log_params({"model_name": model_name, "seed": seed})
    log_artifact(model_path)
    (settings.models_dir / "mlflow_run_id.txt").write_text(run_id)

    logger.info("Trained %s (seed=%d), mlflow run_id=%s", model_name, seed, run_id)


if __name__ == "__main__":
    main()
