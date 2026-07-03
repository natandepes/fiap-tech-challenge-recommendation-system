"""DVC stage: evaluate the trained model and log metrics to MLflow.

Run with: uv run python scripts/evaluate_stage.py
"""

import json
import logging
import pickle

import numpy as np

from reco_system.config import Settings
from reco_system.evaluation.metrics import regression_metrics
from reco_system.tracking.mlflow_utils import log_metrics, resume_run

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    """Evaluate the trained model on the encoded test set and log metrics."""
    settings = Settings()
    with open(settings.models_dir / "model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    run_id = (settings.models_dir / "mlflow_run_id.txt").read_text().strip()

    data = np.load(settings.data_dir / "processed" / "test_encoded.npz")
    predictions = model.predict(data["user_ids"], data["item_ids"])
    metrics = regression_metrics(data["ratings"], predictions)

    with resume_run(run_id):
        log_metrics(metrics)

    with open("metrics.json", "w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    logger.info("Evaluation metrics: %s", metrics)


if __name__ == "__main__":
    main()
