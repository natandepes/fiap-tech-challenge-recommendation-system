"""Tests for the feature engineering orchestration (fit-scope of each strategy)."""

import numpy as np
import pandas as pd

from reco_system.features.pipeline import encode_ratings, fit_encoders


def test_id_encoder_fitted_on_union_transforms_test_only_id_without_key_error() -> None:
    train_df = pd.DataFrame(
        {"userId": [1, 2], "movieId": [10, 20], "rating": [4.0, 3.0]}
    )
    test_df = pd.DataFrame({"userId": [3], "movieId": [30], "rating": [5.0]})

    encoders = fit_encoders(train_df, test_df)
    encoded = encode_ratings(test_df, encoders)

    assert len(encoded["user_ids"]) == 1
    assert len(encoded["item_ids"]) == 1


def test_rating_scaler_fitted_only_on_train_range() -> None:
    train_df = pd.DataFrame(
        {"userId": [1, 2], "movieId": [10, 20], "rating": [1.0, 3.0]}
    )
    test_df = pd.DataFrame(
        {"userId": [1, 2], "movieId": [10, 20], "rating": [0.0, 5.0]}
    )

    encoders = fit_encoders(train_df, test_df)
    encoded_test = encode_ratings(test_df, encoders)

    # Scaler learned range [1.0, 3.0] from train only: test outliers fall
    # outside [0, 1] after scaling, proving train-only fit scope.
    assert encoded_test["ratings"][0] < 0.0
    assert encoded_test["ratings"][1] > 1.0


def test_encode_ratings_returns_arrays_same_length_as_input() -> None:
    train_df = pd.DataFrame(
        {
            "userId": [1, 2, 1],
            "movieId": [10, 20, 20],
            "rating": [4.0, 3.0, 5.0],
        }
    )
    test_df = pd.DataFrame({"userId": [2], "movieId": [10], "rating": [2.0]})

    encoders = fit_encoders(train_df, test_df)
    encoded_train = encode_ratings(train_df, encoders)

    assert len(encoded_train["user_ids"]) == 3
    assert isinstance(encoded_train["user_ids"], np.ndarray)
