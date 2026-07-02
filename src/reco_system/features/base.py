"""Abstract base class for interchangeable preprocessing strategies."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


class PreprocessingStrategy(ABC):
    """Common interface for interchangeable data preprocessing steps.

    Concrete strategies learn parameters from a `fit` array and apply a
    transformation via `transform`. Any code that depends on this interface
    works with any concrete strategy without knowing which one it received.
    """

    @abstractmethod
    def fit(self, data: np.ndarray) -> Self:
        """Learn transformation parameters from the given data.

        Args:
            data: 1-D array of raw values to learn from.

        Returns:
            The fitted strategy instance (self), to allow chaining.
        """
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply the learned transformation to the given data.

        Args:
            data: 1-D array of raw values to transform.

        Returns:
            Transformed array, same shape as `data`.
        """
        raise NotImplementedError
