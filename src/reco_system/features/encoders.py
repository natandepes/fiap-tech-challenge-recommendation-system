"""Encoders that map raw categorical identifiers to contiguous indices."""

from typing import Self

import numpy as np

from reco_system.features.base import PreprocessingStrategy


class CategoricalIdEncoder(PreprocessingStrategy):
    """Maps raw IDs (e.g. `userId`, `movieId`) to contiguous 0..n-1 indices.

    Contiguous indices are required to use raw IDs as embedding-table
    lookups in later stages. Limitation: an ID not seen during `fit` cannot
    be encoded (cold-start for new users/items is not otherwise handled).
    """

    def __init__(self) -> None:
        """Initialize with no learned mapping."""
        self._id_to_index: dict[int, int] = {}

    def fit(self, data: np.ndarray) -> Self:
        """Build the ID-to-index mapping from the unique IDs in `data`.

        Args:
            data: 1-D array of raw integer IDs.

        Returns:
            self.
        """
        unique_ids = sorted(int(raw_id) for raw_id in np.unique(data))
        self._id_to_index = {raw_id: index for index, raw_id in enumerate(unique_ids)}
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Map raw IDs to their learned contiguous indices.

        Args:
            data: 1-D array of raw integer IDs, previously seen in `fit`.

        Returns:
            Array of contiguous indices, same shape as `data`.

        Raises:
            KeyError: If any ID in `data` was not seen during `fit`.
        """
        try:
            return np.array([self._id_to_index[int(raw_id)] for raw_id in data])
        except KeyError as error:
            raise KeyError(
                f"ID {error.args[0]} was not seen during fit (cold-start)"
            ) from error

    def known_indices(self) -> np.ndarray:
        """Returns the full vocabulary of encoded indices learned in `fit`.

        Returns:
            Sorted array of contiguous encoded indices (0..n-1) — the same
            index space used for embedding-table lookups, not raw IDs.
        """
        return np.array(sorted(self._id_to_index.values()))
