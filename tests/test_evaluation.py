"""Tests for regression evaluation metrics."""

import numpy as np
import pytest

from reco_system.evaluation.metrics import regression_metrics


def test_regression_metrics_are_zero_for_perfect_predictions() -> None:
    y = np.array([1.0, 2.0, 3.0])

    metrics = regression_metrics(y, y)

    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)


def test_regression_metrics_with_constant_error() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = y_true + 0.5

    metrics = regression_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["rmse"] == pytest.approx(0.5)


def test_regression_metrics_returns_expected_keys() -> None:
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.5, 1.5])

    metrics = regression_metrics(y_true, y_pred)

    assert set(metrics.keys()) == {"rmse", "mae"}
