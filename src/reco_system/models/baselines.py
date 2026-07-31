"""Baseline recommendation models used for comparison and Factory demos."""

from typing import Self

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF

from reco_system.models.base import RecommenderModel


class PopularityModel(RecommenderModel):
    """Predicts each item's damped mean rating (the IMDb weighted rating).

    A plain per-item mean is not a popularity baseline: an item with a
    single 5.0 outranks one with 300 ratings averaging 4.2, so the ranking
    metrics end up dominated by obscure items and score near `RandomModel`.
    Damping toward the global mean, `(n*item_mean + m*global_mean) /
    (n + m)`, makes the score count-aware — an item needs *both* a high
    mean and enough ratings to reach the top — while staying on the rating
    scale, so RMSE/MAE remain meaningful.

    Limitation: an item never seen during `fit` falls back to the global
    mean rating (cold-start for new items is not otherwise handled).
    """

    def __init__(self, *, damping: float = 10.0) -> None:
        """Stores the damping strength; all other state is learned in `fit`.

        Args:
            damping: The `m` in the formula above, i.e. the number of
                global-mean pseudo-ratings blended into every item. 0
                reduces the model to the plain per-item mean.
        """
        self._damping = damping
        self._item_scores: dict[int, float] = {}
        self._global_mean: float = 0.0

    def fit(
        self, user_ids: np.ndarray, item_ids: np.ndarray, ratings: np.ndarray
    ) -> Self:
        """Compute the damped mean rating per item and the global mean.

        Args:
            user_ids: Unused, kept for interface compatibility.
            item_ids: Array of item identifiers, shape (n_samples,).
            ratings: Array of ratings, shape (n_samples,).

        Returns:
            self.
        """
        del user_ids
        self._global_mean = float(np.mean(ratings))
        counts = np.bincount(item_ids)
        sums = np.bincount(item_ids, weights=ratings)
        observed = np.flatnonzero(counts)
        damped = (sums[observed] + self._damping * self._global_mean) / (
            counts[observed] + self._damping
        )
        self._item_scores = {
            int(item): float(score) for item, score in zip(observed, damped)
        }
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Predict the learned damped mean rating for each item.

        Args:
            user_ids: Unused, kept for interface compatibility.
            item_ids: Array of item identifiers, shape (n_samples,).

        Returns:
            Array of predicted ratings, shape (n_samples,).
        """
        del user_ids
        return np.array(
            [self._item_scores.get(int(item), self._global_mean) for item in item_ids]
        )


class RandomModel(RecommenderModel):
    """Predicts a uniformly random rating within the range seen during fit.

    Serves as a minimum-bar baseline: any useful model must beat this.
    """

    def __init__(self, seed: int = 42) -> None:
        """Initialize with a fixed seed for reproducibility.

        Args:
            seed: Seed for the internal random generator.
        """
        self._rng = np.random.default_rng(seed)
        self._min_rating: float = 0.0
        self._max_rating: float = 0.0

    def fit(
        self, user_ids: np.ndarray, item_ids: np.ndarray, ratings: np.ndarray
    ) -> Self:
        """Store the observed rating range.

        Args:
            user_ids: Unused, kept for interface compatibility.
            item_ids: Unused, kept for interface compatibility.
            ratings: Array of ratings, shape (n_samples,).

        Returns:
            self.
        """
        del user_ids, item_ids
        self._min_rating = float(np.min(ratings))
        self._max_rating = float(np.max(ratings))
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Predict uniformly random ratings within the fitted range.

        Args:
            user_ids: Array of user identifiers, shape (n_samples,).
            item_ids: Unused, kept for interface compatibility.

        Returns:
            Array of predicted ratings, shape (n_samples,).
        """
        del item_ids
        return self._rng.uniform(self._min_rating, self._max_rating, size=len(user_ids))


class NMFModel(RecommenderModel):
    """Non-negative matrix factorization baseline (scikit-learn `NMF`).

    Limitation: entries absent from the fitted user×item matrix are
    implicitly 0 (standard sparse-factorization approximation); a user/item
    index never seen during `fit` falls back to the global mean rating,
    same cold-start handling as `PopularityModel`.
    """

    def __init__(self, *, n_components: int = 20, seed: int = 42) -> None:
        """Stores hyperparameters; the internal `NMF` is built in `fit`.

        Args:
            n_components: Rank of the factorization (`W`/`H` inner dim).
            seed: Forwarded as `random_state` to `sklearn.decomposition.NMF`.
        """
        self._n_components = n_components
        self._seed = seed
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None
        self._global_mean: float = 0.0

    def fit(
        self, user_ids: np.ndarray, item_ids: np.ndarray, ratings: np.ndarray
    ) -> Self:
        """Factorizes the sparse user×item ratings matrix via NMF.

        Args:
            user_ids: Array of encoded user indices, shape (n_samples,).
            item_ids: Array of encoded item indices, shape (n_samples,).
            ratings: Array of ratings in [0, 1], shape (n_samples,).

        Returns:
            self.
        """
        self._global_mean = float(np.mean(ratings))
        n_users = int(user_ids.max()) + 1
        n_items = int(item_ids.max()) + 1
        matrix = csr_matrix((ratings, (user_ids, item_ids)), shape=(n_users, n_items))
        nmf = NMF(n_components=self._n_components, random_state=self._seed)
        self._user_factors = nmf.fit_transform(matrix)
        self._item_factors = nmf.components_
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Predicts `dot(W[user], H[:, item])`, clipped to [0, 1].

        Args:
            user_ids: Array of encoded user indices, shape (n_samples,).
            item_ids: Array of encoded item indices, shape (n_samples,).

        Returns:
            Array of predicted scores in [0, 1], shape (n_samples,).
        """
        predictions = np.empty(len(user_ids), dtype=float)
        n_known_users = self._user_factors.shape[0]
        n_known_items = self._item_factors.shape[1]
        for i, (user, item) in enumerate(zip(user_ids, item_ids)):
            if user >= n_known_users or item >= n_known_items:
                predictions[i] = self._global_mean
            else:
                predictions[i] = np.dot(
                    self._user_factors[user], self._item_factors[:, item]
                )
        return np.clip(predictions, 0.0, 1.0)
