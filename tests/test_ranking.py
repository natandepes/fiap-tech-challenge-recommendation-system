"""Tests for ranking metrics via negative sampling."""

import numpy as np

from reco_system.evaluation.ranking import ranking_metrics


class _TopItemModel:
    """Scores a fixed "always wins" item highest for every user."""

    def __init__(self, top_item: int) -> None:
        self._top_item = top_item

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        return np.where(item_ids == self._top_item, 1.0, 0.0)


def test_ranking_metrics_hr_is_one_when_relevant_item_always_scores_highest() -> None:
    train_data = {"user_ids": np.array([0]), "item_ids": np.array([5])}
    test_data = {
        "user_ids": np.array([0]),
        "item_ids": np.array([1]),
        "ratings": np.array([1.0]),
    }
    item_catalog = np.arange(20)
    model = _TopItemModel(top_item=1)

    metrics = ranking_metrics(
        model,
        train_data,
        test_data,
        item_catalog,
        relevance_threshold=0.5,
        k=10,
        n_negatives=10,
        seed=42,
    )

    assert metrics["hr@10"] == 1.0
    assert metrics["ndcg@10"] == 1.0
    assert metrics["map@10"] == 1.0


def test_ranking_metrics_zero_when_relevant_item_never_scores_highest() -> None:
    train_data = {"user_ids": np.array([0]), "item_ids": np.array([5])}
    test_data = {
        "user_ids": np.array([0]),
        "item_ids": np.array([1]),
        "ratings": np.array([1.0]),
    }
    item_catalog = np.arange(20)
    model = _TopItemModel(top_item=2)

    metrics = ranking_metrics(
        model,
        train_data,
        test_data,
        item_catalog,
        relevance_threshold=0.5,
        k=10,
        n_negatives=10,
        seed=42,
    )

    assert metrics["hr@10"] == 0.0
    assert metrics["ndcg@10"] == 0.0
    assert metrics["map@10"] == 0.0


def test_ranking_metrics_generates_one_instance_per_relevant_row() -> None:
    train_data = {"user_ids": np.array([]), "item_ids": np.array([])}
    test_data = {
        "user_ids": np.array([0, 0, 0]),
        "item_ids": np.array([1, 2, 3]),
        "ratings": np.array([1.0, 1.0, 0.1]),
    }
    item_catalog = np.arange(20)
    calls: list[int] = []

    class _CountingModel:
        def predict(self, user_ids, item_ids):
            calls.append(len(user_ids))
            return np.zeros(len(user_ids))

    ranking_metrics(
        _CountingModel(),
        train_data,
        test_data,
        item_catalog,
        relevance_threshold=0.5,
        k=10,
        n_negatives=5,
        seed=42,
    )

    # 2 relevant rows (rating >= 0.5) => 2 instances of 1 + 5 candidates each.
    assert calls == [12]


def test_ranking_metrics_keys_are_suffixed_by_the_configured_k() -> None:
    train_data = {"user_ids": np.array([0]), "item_ids": np.array([5])}
    test_data = {
        "user_ids": np.array([0]),
        "item_ids": np.array([1]),
        "ratings": np.array([1.0]),
    }
    item_catalog = np.arange(20)
    model = _TopItemModel(top_item=1)

    metrics = ranking_metrics(
        model,
        train_data,
        test_data,
        item_catalog,
        relevance_threshold=0.5,
        k=5,
        n_negatives=10,
        seed=42,
    )

    assert set(metrics) == {"hr@5", "ndcg@5", "map@5"}
    assert "hr@10" not in metrics


def test_ranking_metrics_excludes_all_test_items_from_negative_pool() -> None:
    train_data = {"user_ids": np.array([]), "item_ids": np.array([])}
    test_data = {
        "user_ids": np.array([0, 0]),
        "item_ids": np.array([1, 2]),
        "ratings": np.array([1.0, 0.1]),
    }
    item_catalog = np.arange(5)  # only {0, 3, 4} are eligible negatives
    seen_items: set[int] = set()

    class _RecordingModel:
        def predict(self, user_ids, item_ids):
            seen_items.update(item_ids.tolist())
            return np.zeros(len(user_ids))

    ranking_metrics(
        _RecordingModel(),
        train_data,
        test_data,
        item_catalog,
        relevance_threshold=0.5,
        k=10,
        n_negatives=99,
        seed=42,
    )

    assert 2 not in seen_items
