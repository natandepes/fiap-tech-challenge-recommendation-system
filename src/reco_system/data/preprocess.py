"""Loading and splitting of raw MovieLens ratings."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw_ratings(path: Path) -> pd.DataFrame:
    """Load the raw MovieLens ratings CSV.

    Args:
        path: Path to `ratings.csv`.

    Returns:
        DataFrame with columns `userId`, `movieId`, `rating`, `timestamp`.
    """
    return pd.read_csv(path)


def split_ratings(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ratings into train/test sets, deterministically.

    Args:
        df: Ratings DataFrame, as returned by `load_raw_ratings`.
        test_size: Fraction of rows to hold out for the test set.
        seed: Seed for the random split, for reproducibility.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)
    return train_df, test_df
