"""Abstract base class for recommendation models."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


class RecommenderModel(ABC):
    """Common interface for recommendation models.

    Concrete implementations learn from (user_id, item_id, rating) triples
    and predict a rating (or relevance score) for unseen pairs.
    """

    @abstractmethod
    def fit(
        self, user_ids: np.ndarray, item_ids: np.ndarray, ratings: np.ndarray
    ) -> Self:
        """Fit the model on interaction data.

        Subclasses may accept additional keyword-only parameters with a
        default of `None` (e.g. `EmbeddingMFModel` accepts `val_user_ids`/
        `val_item_ids`/`val_ratings` to enable early stopping) — this base
        signature is the contract every caller can rely on; extra kwargs
        are opt-in extensions, never required.

        Args:
            user_ids: Array of user identifiers, shape (n_samples,).
            item_ids: Array of item identifiers, shape (n_samples,).
            ratings: Array of ratings, shape (n_samples,).

        Returns:
            The fitted model instance (self), to allow chaining.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Predict ratings for the given user/item pairs.

        Args:
            user_ids: Array of user identifiers, shape (n_samples,).
            item_ids: Array of item identifiers, shape (n_samples,).

        Returns:
            Array of predicted ratings, shape (n_samples,).
        """
        raise NotImplementedError
