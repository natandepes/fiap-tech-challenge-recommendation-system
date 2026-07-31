"""Tests for the pure model-comparison logic used by promote_model.py."""

import pytest

from reco_system.tracking.promotion import compare_models


def test_compare_models_picks_max_winner_for_ranking_metrics() -> None:
    metrics_by_model = {
        "popularity": {
            "rmse": 1.0,
            "mae": 0.8,
            "hr@10": 0.1,
            "ndcg@10": 0.05,
            "map@10": 0.03,
        },
        "embedding": {
            "rmse": 0.9,
            "mae": 0.7,
            "hr@10": 0.4,
            "ndcg@10": 0.2,
            "map@10": 0.15,
        },
    }

    result = compare_models(metrics_by_model)

    assert result["winner_per_metric"]["hr@10"] == "embedding"
    assert result["winner_per_metric"]["ndcg@10"] == "embedding"
    assert result["winner_per_metric"]["map@10"] == "embedding"


def test_compare_models_picks_min_winner_for_error_metrics() -> None:
    # embedding has the *higher* rmse/mae but would win if direction were
    # (wrongly) treated as "higher is better" — this must not happen.
    metrics_by_model = {
        "popularity": {
            "rmse": 0.5,
            "mae": 0.4,
            "hr@10": 0.1,
            "ndcg@10": 0.05,
            "map@10": 0.03,
        },
        "embedding": {
            "rmse": 0.9,
            "mae": 0.7,
            "hr@10": 0.4,
            "ndcg@10": 0.2,
            "map@10": 0.15,
        },
    }

    result = compare_models(metrics_by_model)

    assert result["winner_per_metric"]["rmse"] == "popularity"
    assert result["winner_per_metric"]["mae"] == "popularity"


def test_compare_models_includes_full_metrics_table() -> None:
    metrics_by_model = {
        "popularity": {
            "rmse": 1.0,
            "mae": 0.8,
            "hr@10": 0.1,
            "ndcg@10": 0.05,
            "map@10": 0.03,
        },
        "embedding": {
            "rmse": 0.9,
            "mae": 0.7,
            "hr@10": 0.4,
            "ndcg@10": 0.2,
            "map@10": 0.15,
        },
    }

    result = compare_models(metrics_by_model)

    assert result["models"] == metrics_by_model


def test_compare_models_rejects_a_single_model() -> None:
    # A lone model wins all 5 metrics by default. That is the bug this
    # guard exists to prevent: `make train` + `make promote` on a fresh
    # clone used to write a comparison claiming a clean sweep.
    metrics_by_model = {
        "embedding": {
            "rmse": 0.9,
            "mae": 0.7,
            "hr@10": 0.4,
            "ndcg@10": 0.2,
            "map@10": 0.15,
        },
    }

    with pytest.raises(ValueError, match="Cannot compare 1 model"):
        compare_models(metrics_by_model)


def test_compare_models_rejects_an_empty_comparison() -> None:
    with pytest.raises(ValueError, match="found: none"):
        compare_models({})


def test_compare_models_error_points_at_the_compare_target() -> None:
    with pytest.raises(ValueError, match="make compare"):
        compare_models({"embedding": {"rmse": 0.9}})
