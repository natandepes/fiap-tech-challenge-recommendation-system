"""DVC stage: split raw MovieLens ratings into train/test CSVs.

Run with: uv run python scripts/preprocess_stage.py
"""

import logging

import yaml

from reco_system.config import Settings
from reco_system.data.preprocess import load_raw_ratings, split_ratings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    """Load raw ratings, split them, and write train/test CSVs."""
    settings = Settings()
    with open("configs/preprocess.yaml") as config_file:
        config = yaml.safe_load(config_file)

    raw_path = settings.data_dir / "raw" / "ml-latest-small" / "ratings.csv"
    ratings_df = load_raw_ratings(raw_path)
    train_df, test_df = split_ratings(
        ratings_df, test_size=config["test_size"], seed=config["seed"]
    )

    processed_dir = settings.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    logger.info(
        "Wrote %d train rows and %d test rows to %s",
        len(train_df),
        len(test_df),
        processed_dir,
    )


if __name__ == "__main__":
    main()
