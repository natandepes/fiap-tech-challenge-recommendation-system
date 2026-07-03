"""Orchestration of Strategy preprocessors: fit-scope decisions live here."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from reco_system.features.encoders import CategoricalIdEncoder
from reco_system.features.scalers import MinMaxRatingScaler


@dataclass
class FittedEncoders:
    """Bundle of preprocessing strategies fitted for one pipeline run.

    Attributes:
        user_encoder: Fitted on the union of train+test `userId` values.
        item_encoder: Fitted on the union of train+test `movieId` values.
        rating_scaler: Fitted on train `rating` values only.
    """

    user_encoder: CategoricalIdEncoder
    item_encoder: CategoricalIdEncoder
    rating_scaler: MinMaxRatingScaler


def fit_encoders(train_df: pd.DataFrame, test_df: pd.DataFrame) -> FittedEncoders:
    """Fit the ID encoders on train+test union and the scaler on train only.

    Args:
        train_df: Training ratings, with `userId`, `movieId`, `rating` columns.
        test_df: Test ratings, same columns as `train_df`.

    Returns:
        A `FittedEncoders` bundle ready to call `encode_ratings` with.
    """
    all_users = pd.concat([train_df["userId"], test_df["userId"]]).to_numpy()
    all_items = pd.concat([train_df["movieId"], test_df["movieId"]]).to_numpy()

    user_encoder = CategoricalIdEncoder().fit(all_users)
    item_encoder = CategoricalIdEncoder().fit(all_items)
    rating_scaler = MinMaxRatingScaler().fit(train_df["rating"].to_numpy())

    return FittedEncoders(
        user_encoder=user_encoder,
        item_encoder=item_encoder,
        rating_scaler=rating_scaler,
    )


def encode_ratings(df: pd.DataFrame, encoders: FittedEncoders) -> dict[str, np.ndarray]:
    """Encode a ratings DataFrame using previously fitted encoders.

    Args:
        df: Ratings DataFrame, with `userId`, `movieId`, `rating` columns.
        encoders: A `FittedEncoders` bundle, as returned by `fit_encoders`.

    Returns:
        Dict with keys `"user_ids"`, `"item_ids"`, `"ratings"`, each a 1-D array.
    """
    return {
        "user_ids": encoders.user_encoder.transform(df["userId"].to_numpy()),
        "item_ids": encoders.item_encoder.transform(df["movieId"].to_numpy()),
        "ratings": encoders.rating_scaler.transform(df["rating"].to_numpy()),
    }
