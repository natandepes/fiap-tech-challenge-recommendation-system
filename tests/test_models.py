"""Tests for the Factory pattern and baseline recommendation models."""

import numpy as np
import pytest

from reco_system.models.base import RecommenderModel
from reco_system.models.baselines import NMFModel, PopularityModel, RandomModel
from reco_system.models.embedding import EmbeddingMFModel, EmbeddingMLPModel
from reco_system.models.factory import ModelFactory, build_model_kwargs


def _encoded_ratings(n: int = 200, num_users: int = 10, num_items: int = 15):
    rng = np.random.default_rng(1)
    user_ids = rng.integers(0, num_users, size=n)
    item_ids = rng.integers(0, num_items, size=n)
    ratings = rng.uniform(0.0, 1.0, size=n)
    return user_ids, item_ids, ratings


def _low_rank_ratings(num_users: int = 40, num_items: int = 30, rank: int = 3):
    """Builds every (user, item) pair with ratings from a low-rank signal.

    Structure a matrix-factorization model can actually recover, so failing
    to beat the constant-mean predictor on it means the model is not
    learning — not that the task was impossible.
    """
    rng = np.random.default_rng(0)
    user_factors = rng.normal(size=(num_users, rank))
    item_factors = rng.normal(size=(num_items, rank))
    logits = user_factors @ item_factors.T / np.sqrt(rank)
    users, items = np.meshgrid(
        np.arange(num_users), np.arange(num_items), indexing="ij"
    )
    return users.ravel(), items.ravel(), (1.0 / (1.0 + np.exp(-logits))).ravel()


def test_embedding_mf_model_starts_without_saturating_the_sigmoid() -> None:
    """`nn.Embedding` defaults to N(0, 1), which saturates a 32-dim dot product.

    Beyond sigmoid's tails MSELoss backpropagates a near-zero gradient, so
    a saturated init leaves the model stuck where it started.
    """
    model = EmbeddingMFModel(num_users=200, num_items=200, embedding_dim=32)
    user_ids = np.arange(200)
    item_ids = np.arange(199, -1, -1)

    scores = model.predict(user_ids, item_ids)

    assert np.all((scores > 0.01) & (scores < 0.99))


def test_embedding_mf_model_beats_the_constant_mean_predictor() -> None:
    """Regression: `embedding` used to score at the `random` baseline.

    Asserts on the symptom rather than the init, so any future cause of the
    model failing to learn trips this too.
    """
    user_ids, item_ids, ratings = _low_rank_ratings()
    # `embedding_dim` matches configs/train.yaml on purpose: the dot
    # product's spread grows with it, so a smaller width would not
    # reproduce the saturation regime the production model trains in.
    model = EmbeddingMFModel(
        num_users=40, num_items=30, embedding_dim=32, epochs=60, learning_rate=0.01
    )

    model.fit(user_ids, item_ids, ratings)

    model_mse = float(np.mean((model.predict(user_ids, item_ids) - ratings) ** 2))
    assert model_mse < 0.5 * float(np.var(ratings))


def test_embedding_model_fit_predict_shapes_and_range() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()
    model = EmbeddingMFModel(num_users=10, num_items=15, epochs=2, seed=42)

    model.fit(user_ids, item_ids, ratings)
    predictions = model.predict(user_ids, item_ids)

    assert predictions.shape == ratings.shape
    assert np.all(predictions >= 0.0) and np.all(predictions <= 1.0)


def test_embedding_model_predict_handles_index_only_known_by_encoder() -> None:
    user_ids, item_ids, ratings = _encoded_ratings(num_users=10, num_items=15)
    model = EmbeddingMFModel(num_users=10, num_items=15, epochs=1, seed=42)
    model.fit(user_ids, item_ids, ratings)

    prediction = model.predict(np.array([9]), np.array([14]))

    assert prediction.shape == (1,)


def test_embedding_model_is_deterministic_with_same_seed() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()

    model_a = EmbeddingMFModel(num_users=10, num_items=15, epochs=2, seed=42)
    model_a.fit(user_ids, item_ids, ratings)
    model_b = EmbeddingMFModel(num_users=10, num_items=15, epochs=2, seed=42)
    model_b.fit(user_ids, item_ids, ratings)

    np.testing.assert_array_equal(
        model_a.predict(user_ids, item_ids), model_b.predict(user_ids, item_ids)
    )


def test_embedding_model_without_val_data_trains_fixed_epochs() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()
    model = EmbeddingMFModel(num_users=10, num_items=15, epochs=3, seed=42)

    model.fit(user_ids, item_ids, ratings)

    assert model.training_history["epochs_ran"] == 3
    assert model.training_history["early_stopped"] is False


def test_embedding_model_with_val_data_enables_early_stopping() -> None:
    user_ids, item_ids, ratings = _encoded_ratings(n=150)
    val_user_ids, val_item_ids, val_ratings = _encoded_ratings(n=30)
    model = EmbeddingMFModel(
        num_users=10, num_items=15, epochs=200, patience=2, learning_rate=0.05, seed=42
    )

    model.fit(
        user_ids,
        item_ids,
        ratings,
        val_user_ids=val_user_ids,
        val_item_ids=val_item_ids,
        val_ratings=val_ratings,
    )

    assert model.training_history["epochs_ran"] < 200
    assert model.net is not None


def test_embedding_model_net_property_exposes_nn_module() -> None:
    from torch import nn

    model = EmbeddingMFModel(num_users=5, num_items=5, epochs=1, seed=42)

    assert isinstance(model.net, nn.Module)


def test_embedding_mlp_model_fit_predict_shapes_and_range() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()
    model = EmbeddingMLPModel(num_users=10, num_items=15, epochs=2, seed=42)

    model.fit(user_ids, item_ids, ratings)
    predictions = model.predict(user_ids, item_ids)

    assert predictions.shape == ratings.shape
    assert np.all(predictions >= 0.0) and np.all(predictions <= 1.0)


def test_embedding_mlp_model_has_dense_layers() -> None:
    from torch import nn

    model = EmbeddingMLPModel(
        num_users=10, num_items=15, embedding_dim=8, hidden_dim=16, epochs=1, seed=42
    )

    linear_layers = [m for m in model.net.modules() if isinstance(m, nn.Linear)]
    assert len(linear_layers) == 2
    assert linear_layers[0].in_features == 16
    assert linear_layers[0].out_features == 16
    assert linear_layers[1].out_features == 1
    assert any(isinstance(m, nn.ReLU) for m in model.net.modules())


def test_embedding_mlp_model_is_deterministic_with_same_seed() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()

    model_a = EmbeddingMLPModel(num_users=10, num_items=15, epochs=2, seed=42)
    model_a.fit(user_ids, item_ids, ratings)
    model_b = EmbeddingMLPModel(num_users=10, num_items=15, epochs=2, seed=42)
    model_b.fit(user_ids, item_ids, ratings)

    np.testing.assert_allclose(
        model_a.predict(user_ids, item_ids), model_b.predict(user_ids, item_ids)
    )


def test_embedding_mlp_model_with_val_data_enables_early_stopping() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()
    val_user_ids, val_item_ids, val_ratings = _encoded_ratings(n=50)
    model = EmbeddingMLPModel(
        num_users=10, num_items=15, epochs=30, patience=1, seed=42
    )

    model.fit(
        user_ids,
        item_ids,
        ratings,
        val_user_ids=val_user_ids,
        val_item_ids=val_item_ids,
        val_ratings=val_ratings,
    )

    assert model.training_history["val_loss"]
    assert model.training_history["epochs_ran"] <= 30
    assert "best_epoch" in model.training_history


def test_embedding_mf_and_mlp_produce_different_predictions() -> None:
    user_ids, item_ids, ratings = _encoded_ratings()

    mf = EmbeddingMFModel(num_users=10, num_items=15, epochs=2, seed=42)
    mf.fit(user_ids, item_ids, ratings)
    mlp = EmbeddingMLPModel(num_users=10, num_items=15, epochs=2, seed=42)
    mlp.fit(user_ids, item_ids, ratings)

    assert not np.allclose(
        mf.predict(user_ids, item_ids), mlp.predict(user_ids, item_ids)
    )


def test_factory_creates_popularity_model() -> None:
    model = ModelFactory.create("popularity")

    assert isinstance(model, PopularityModel)


def test_factory_creates_random_model_with_kwargs() -> None:
    model = ModelFactory.create("random", seed=7)

    assert isinstance(model, RandomModel)


def test_factory_unknown_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown model 'bogus'"):
        ModelFactory.create("bogus")


def test_factory_register_adds_new_model() -> None:
    class DummyModel(RecommenderModel):
        def fit(self, user_ids, item_ids, ratings):
            return self

        def predict(self, user_ids, item_ids):
            return np.zeros(len(user_ids))

    ModelFactory.register("dummy", DummyModel)

    model = ModelFactory.create("dummy")

    assert isinstance(model, DummyModel)


def test_popularity_model_undamped_predicts_item_mean_rating() -> None:
    user_ids = np.array([1, 1, 2, 2])
    item_ids = np.array([10, 20, 10, 20])
    ratings = np.array([4.0, 2.0, 5.0, 3.0])
    model = PopularityModel(damping=0.0).fit(user_ids, item_ids, ratings)

    predictions = model.predict(user_ids, np.array([10, 20]))

    assert predictions == pytest.approx([4.5, 2.5])


def test_popularity_model_damps_item_mean_toward_global_mean() -> None:
    user_ids = np.array([1, 1, 2])
    item_ids = np.array([10, 20, 20])
    ratings = np.array([5.0, 2.0, 2.0])
    # global mean = 3.0; item 10 has one 5.0, item 20 has two 2.0s.
    model = PopularityModel(damping=1.0).fit(user_ids, item_ids, ratings)

    predictions = model.predict(user_ids[:2], np.array([10, 20]))

    # item 10: (5 + 1*3) / (1 + 1) = 4.0; item 20: (4 + 1*3) / (2 + 1) = 7/3.
    assert predictions == pytest.approx([4.0, 7.0 / 3.0])


def test_popularity_model_ranks_well_rated_item_below_a_popular_one() -> None:
    """A single 5.0 must not outrank an item many users rated highly.

    The catalog filler matters: damping pulls toward the *global* mean, so
    the effect only shows when that mean sits below both items — as it does
    on any real catalog, where most items are unremarkable.
    """
    filler_items = np.arange(100, 150)
    item_ids = np.concatenate(([10], [20] * 50, filler_items))
    ratings = np.concatenate(([5.0], [4.2] * 50, np.full(len(filler_items), 3.0)))
    user_ids = np.arange(len(item_ids))
    model = PopularityModel(damping=10.0).fit(user_ids, item_ids, ratings)

    lucky_score, popular_score = model.predict(user_ids[:2], np.array([10, 20]))

    assert popular_score > lucky_score
    # The plain per-item mean gets this backwards — that was the defect.
    undamped = PopularityModel(damping=0.0).fit(user_ids, item_ids, ratings)
    assert undamped.predict(user_ids[:2], np.array([10, 20]))[0] == pytest.approx(5.0)


def test_popularity_model_falls_back_to_global_mean_for_unseen_item() -> None:
    user_ids = np.array([1, 2])
    item_ids = np.array([10, 10])
    ratings = np.array([4.0, 2.0])
    model = PopularityModel().fit(user_ids, item_ids, ratings)

    prediction = model.predict(np.array([1]), np.array([999]))

    assert prediction == pytest.approx([3.0])


def test_random_model_predicts_within_fitted_range() -> None:
    user_ids = np.array([1, 2, 3])
    item_ids = np.array([10, 20, 30])
    ratings = np.array([1.0, 3.0, 5.0])
    model = RandomModel(seed=0).fit(user_ids, item_ids, ratings)

    predictions = model.predict(user_ids, item_ids)

    assert len(predictions) == 3
    assert np.all(predictions >= 1.0)
    assert np.all(predictions <= 5.0)


def test_random_model_is_reproducible_with_same_seed() -> None:
    user_ids = np.array([1, 2, 3])
    item_ids = np.array([10, 20, 30])
    ratings = np.array([1.0, 3.0, 5.0])
    model_a = RandomModel(seed=123).fit(user_ids, item_ids, ratings)
    model_b = RandomModel(seed=123).fit(user_ids, item_ids, ratings)

    predictions_a = model_a.predict(user_ids, item_ids)
    predictions_b = model_b.predict(user_ids, item_ids)

    np.testing.assert_array_equal(predictions_a, predictions_b)


def test_nmf_model_predicts_within_zero_one_range() -> None:
    user_ids = np.array([0, 0, 1, 1, 2, 2])
    item_ids = np.array([0, 1, 0, 1, 0, 1])
    ratings = np.array([1.0, 0.5, 0.8, 0.2, 0.6, 0.9])
    model = NMFModel(n_components=2, seed=42).fit(user_ids, item_ids, ratings)

    predictions = model.predict(user_ids, item_ids)

    assert predictions.shape == ratings.shape
    assert np.all(predictions >= 0.0) and np.all(predictions <= 1.0)


def test_nmf_model_falls_back_to_global_mean_for_unseen_index() -> None:
    user_ids = np.array([0, 0, 1, 1])
    item_ids = np.array([0, 1, 0, 1])
    ratings = np.array([1.0, 0.5, 0.8, 0.2])
    model = NMFModel(n_components=2, seed=42).fit(user_ids, item_ids, ratings)

    prediction = model.predict(np.array([99]), np.array([99]))

    assert prediction == pytest.approx([np.mean(ratings)])


def test_nmf_model_is_deterministic_with_same_seed() -> None:
    user_ids = np.array([0, 0, 1, 1, 2, 2])
    item_ids = np.array([0, 1, 0, 1, 0, 1])
    ratings = np.array([1.0, 0.5, 0.8, 0.2, 0.6, 0.9])

    model_a = NMFModel(n_components=2, seed=42).fit(user_ids, item_ids, ratings)
    model_b = NMFModel(n_components=2, seed=42).fit(user_ids, item_ids, ratings)

    np.testing.assert_allclose(
        model_a.predict(user_ids, item_ids), model_b.predict(user_ids, item_ids)
    )


def test_factory_creates_svd_nmf_model() -> None:
    model = ModelFactory.create("svd_nmf", n_components=5, seed=1)

    assert type(model).__name__ == "NMFModel"


def test_factory_creates_embedding_model() -> None:
    model = ModelFactory.create("embedding", num_users=5, num_items=5, epochs=1)

    assert type(model).__name__ == "EmbeddingMFModel"


class _FakeEncoder:
    def __init__(self, n: int) -> None:
        self._n = n

    def known_indices(self):
        return np.arange(self._n)


class _FakeEncoders:
    def __init__(self, n_users: int, n_items: int) -> None:
        self.user_encoder = _FakeEncoder(n_users)
        self.item_encoder = _FakeEncoder(n_items)


@pytest.mark.parametrize(
    ("model_name", "config", "expected"),
    [
        ("popularity", {"seed": 42, "damping": 10.0}, {"damping": 10.0}),
        ("random", {"seed": 42}, {"seed": 42}),
        (
            "svd_nmf",
            {"seed": 42, "n_components": 10},
            {"n_components": 10, "seed": 42},
        ),
    ],
)
def test_build_model_kwargs_non_embedding_cases(model_name, config, expected) -> None:
    encoders = _FakeEncoders(n_users=3, n_items=4)

    kwargs = build_model_kwargs(model_name, config, encoders)

    assert kwargs == expected
    ModelFactory.create(model_name, **kwargs)


def test_build_model_kwargs_embedding_case() -> None:
    encoders = _FakeEncoders(n_users=3, n_items=4)
    config = {
        "seed": 42,
        "embedding_dim": 8,
        "epochs": 1,
        "batch_size": 16,
        "learning_rate": 0.01,
        "patience": 2,
    }

    kwargs = build_model_kwargs("embedding", config, encoders)

    assert kwargs == {
        "num_users": 3,
        "num_items": 4,
        "embedding_dim": 8,
        "epochs": 1,
        "batch_size": 16,
        "learning_rate": 0.01,
        "patience": 2,
        "seed": 42,
    }
    ModelFactory.create("embedding", **kwargs)


def test_factory_creates_embedding_mlp_model() -> None:
    model = ModelFactory.create("embedding_mlp", num_users=5, num_items=5, epochs=1)

    assert type(model).__name__ == "EmbeddingMLPModel"


def test_build_model_kwargs_embedding_mlp_case_adds_hidden_dim() -> None:
    encoders = _FakeEncoders(n_users=3, n_items=4)
    config = {
        "seed": 42,
        "embedding_dim": 8,
        "epochs": 1,
        "batch_size": 16,
        "learning_rate": 0.01,
        "patience": 2,
        "hidden_dim": 32,
    }

    kwargs = build_model_kwargs("embedding_mlp", config, encoders)

    assert kwargs == {
        "num_users": 3,
        "num_items": 4,
        "embedding_dim": 8,
        "epochs": 1,
        "batch_size": 16,
        "learning_rate": 0.01,
        "patience": 2,
        "seed": 42,
        "hidden_dim": 32,
    }
    ModelFactory.create("embedding_mlp", **kwargs)
