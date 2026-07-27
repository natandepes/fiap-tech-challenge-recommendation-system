"""Derives a validation split from the train set without touching test."""

import numpy as np


def split_validation(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    ratings: np.ndarray,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Splits train rows into a smaller train fold and a validation fold.

    The test set is untouched by this function; it only slices a fraction
    out of what was previously the full train set, for early stopping.

    Args:
        user_ids: Train user indices, shape (n_samples,).
        item_ids: Train item indices, shape (n_samples,).
        ratings: Train ratings, shape (n_samples,).
        val_fraction: Fraction of rows to reserve for validation.
        seed: Seed for the row permutation, for reproducibility.

    Returns:
        Tuple `(train_user_ids, train_item_ids, train_ratings,
        val_user_ids, val_item_ids, val_ratings)`.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(user_ids)
    permuted_indices = rng.permutation(n_rows)
    n_val = int(round(n_rows * val_fraction))
    val_idx, train_idx = permuted_indices[:n_val], permuted_indices[n_val:]
    return (
        user_ids[train_idx],
        item_ids[train_idx],
        ratings[train_idx],
        user_ids[val_idx],
        item_ids[val_idx],
        ratings[val_idx],
    )
