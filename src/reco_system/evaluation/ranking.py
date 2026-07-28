"""Ranking metrics (HR@K, NDCG@K, MAP@K) via negative sampling.

Protocol: for each (user, relevant item) row in the test set (rating >=
`relevance_threshold`), sample `n_negatives` items unseen by that user in
train or test, rank the 1+n_negatives candidates by `model.predict()`, and
average HR/NDCG/MAP across all such instances (not per-user) — the
standard NCF/leave-one-out style evaluation. With exactly one relevant item
per instance, `map@10` degenerates to Mean Reciprocal Rank truncated at 10.
"""

import numpy as np

from reco_system.models.base import RecommenderModel


def _negative_pool(
    item_catalog: np.ndarray, excluded: set[int], relevant_item: int
) -> np.ndarray:
    excluded_all = excluded | {relevant_item}
    return np.array([item for item in item_catalog if item not in excluded_all])


def _build_candidates(
    test_data: dict[str, np.ndarray],
    train_data: dict[str, np.ndarray],
    item_catalog: np.ndarray,
    relevance_threshold: float,
    n_negatives: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    seen_by_user: dict[int, set[int]] = {}
    for user, item in zip(train_data["user_ids"], train_data["item_ids"]):
        seen_by_user.setdefault(int(user), set()).add(int(item))
    test_items_by_user: dict[int, set[int]] = {}
    for user, item in zip(test_data["user_ids"], test_data["item_ids"]):
        test_items_by_user.setdefault(int(user), set()).add(int(item))

    relevant_mask = test_data["ratings"] >= relevance_threshold
    all_users: list[int] = []
    all_items: list[int] = []
    group_sizes: list[int] = []
    for user, item in zip(
        test_data["user_ids"][relevant_mask], test_data["item_ids"][relevant_mask]
    ):
        user, item = int(user), int(item)
        excluded = seen_by_user.get(user, set()) | test_items_by_user.get(user, set())
        pool = _negative_pool(item_catalog, excluded, item)
        negatives = rng.choice(pool, size=min(n_negatives, len(pool)), replace=False)
        candidates = np.concatenate(([item], negatives))
        all_users.extend([user] * len(candidates))
        all_items.extend(candidates.tolist())
        group_sizes.append(len(candidates))
    return np.array(all_users), np.array(all_items), group_sizes


def _score_groups(
    scores: np.ndarray, group_sizes: list[int], k: int
) -> dict[str, float]:
    hits, ndcgs, aps = [], [], []
    offset = 0
    for size in group_sizes:
        group_scores = scores[offset : offset + size]
        offset += size
        # Conservative (tie-adverse) rank: any candidate scoring >= the
        # relevant item (index 0) is counted as outranking it, so ties
        # never inflate HR/NDCG/MAP in the relevant item's favor.
        rank = int(np.sum(group_scores >= group_scores[0]) - 1)
        hits.append(1.0 if rank < k else 0.0)
        ndcgs.append(1.0 / np.log2(rank + 2) if rank < k else 0.0)
        aps.append(1.0 / (rank + 1) if rank < k else 0.0)
    return {
        f"hr@{k}": float(np.mean(hits)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"map@{k}": float(np.mean(aps)),
    }


def ranking_metrics(
    model: RecommenderModel,
    train_data: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    item_catalog: np.ndarray,
    *,
    relevance_threshold: float,
    k: int = 10,
    n_negatives: int = 99,
    seed: int = 42,
) -> dict[str, float]:
    """Computes HR@K, NDCG@K, MAP@K over negative-sampled candidate lists.

    Args:
        model: Any fitted `RecommenderModel` (baseline or embedding).
        train_data: Dict with `"user_ids"`/`"item_ids"` (encoded indices)
            from the train fold, used to exclude already-seen items.
        test_data: Dict with `"user_ids"`/`"item_ids"`/`"ratings"` (encoded
            indices, normalized ratings) from the test fold.
        item_catalog: Array of all known encoded item indices (from
            `CategoricalIdEncoder.known_indices()`), used to sample from.
        relevance_threshold: Normalized rating at/above which a test row
            counts as relevant (one evaluation instance per relevant row).
        k: Cutoff for all three metrics. Defaults exist only for unit
            tests; production always passes `configs/evaluate.yaml` values.
        n_negatives: Negatives sampled per instance.
        seed: Seed for negative sampling, independent from the model's own
            training seed.

    Returns:
        Dict with keys `f"hr@{k}"`, `f"ndcg@{k}"`, `f"map@{k}"`.
    """
    rng = np.random.default_rng(seed)
    all_users, all_items, group_sizes = _build_candidates(
        test_data, train_data, item_catalog, relevance_threshold, n_negatives, rng
    )
    scores = model.predict(all_users, all_items)
    return _score_groups(scores, group_sizes, k)
