"""Tests for dataset ingestion and splitting."""

import pandas as pd

from reco_system.data.preprocess import split_ratings


def _sample_ratings(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": range(n),
            "movieId": range(n),
            "rating": [3.0] * n,
        }
    )


def test_split_ratings_is_deterministic_with_same_seed() -> None:
    df = _sample_ratings(20)

    train_a, test_a = split_ratings(df, test_size=0.2, seed=42)
    train_b, test_b = split_ratings(df, test_size=0.2, seed=42)

    pd.testing.assert_frame_equal(
        train_a.reset_index(drop=True), train_b.reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        test_a.reset_index(drop=True), test_b.reset_index(drop=True)
    )


def test_split_ratings_respects_test_size_proportion() -> None:
    df = _sample_ratings(100)

    train_df, test_df = split_ratings(df, test_size=0.2, seed=42)

    assert len(test_df) == 20
    assert len(train_df) == 80
