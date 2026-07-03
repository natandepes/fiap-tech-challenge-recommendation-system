"""Regression metrics for baseline recommendation models."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE and MAE between true and predicted ratings.

    Args:
        y_true: Array of ground-truth ratings.
        y_pred: Array of predicted ratings, same shape as `y_true`.

    Returns:
        Dict with keys `"rmse"` and `"mae"`.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"rmse": rmse, "mae": mae}
