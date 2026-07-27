"""Scalers that normalize numeric values (e.g. ratings) to a fixed range."""

from typing import Self

import numpy as np

from reco_system.features.base import PreprocessingStrategy


class MinMaxRatingScaler(PreprocessingStrategy):
    """Normalizes values to the [0, 1] range using min-max scaling.

    Typically used to normalize raw ratings before feeding them to a model
    that expects bounded inputs/targets.
    """

    def __init__(self) -> None:
        """Initialize with no learned range."""
        self._min_value: float | None = None
        self._max_value: float | None = None

    def fit(self, data: np.ndarray) -> Self:
        """Learn the min and max of `data`.

        Args:
            data: 1-D array of raw numeric values.

        Returns:
            self.
        """
        self._min_value = float(np.min(data))
        self._max_value = float(np.max(data))
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Scale `data` to [0, 1] using the range learned in `fit`.

        Args:
            data: 1-D array of raw numeric values.

        Returns:
            Array of scaled values in [0, 1], same shape as `data`.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self._min_value is None or self._max_value is None:
            raise RuntimeError("MinMaxRatingScaler.transform called before fit")
        value_range = self._max_value - self._min_value
        return (data - self._min_value) / value_range

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Reverses `transform`, mapping [0, 1] values to the original scale.

        Args:
            data: 1-D array of scaled values in [0, 1].

        Returns:
            Array of values in the original rating scale, same shape as
            `data`.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self._min_value is None or self._max_value is None:
            raise RuntimeError("MinMaxRatingScaler.inverse_transform called before fit")
        value_range = self._max_value - self._min_value
        return data * value_range + self._min_value
