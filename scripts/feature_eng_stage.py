"""DVC stage: fit encoders/scaler and encode train/test interactions.

Run with: uv run python scripts/feature_eng_stage.py
"""

import logging
import pickle

import numpy as np
import pandas as pd

from reco_system.config import Settings
from reco_system.features.pipeline import encode_ratings, fit_encoders

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    """Fit encoders on train+test, encode both splits, and persist artifacts."""
    settings = Settings()
    processed_dir = settings.data_dir / "processed"
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    encoders = fit_encoders(train_df, test_df)
    train_encoded = encode_ratings(train_df, encoders)
    test_encoded = encode_ratings(test_df, encoders)

    np.savez(str(processed_dir / "train_encoded"), **train_encoded)
    np.savez(str(processed_dir / "test_encoded"), **test_encoded)

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.models_dir / "encoders.pkl", "wb") as encoders_file:
        pickle.dump(encoders, encoders_file)

    logger.info("Encoded %d train rows and %d test rows", len(train_df), len(test_df))


if __name__ == "__main__":
    main()
