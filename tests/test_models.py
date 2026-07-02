"""Tests for the Factory pattern and baseline recommendation models."""

import numpy as np
import pytest

from reco_system.models.base import RecommenderModel
from reco_system.models.baselines import PopularityModel, RandomModel
from reco_system.models.factory import ModelFactory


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


def test_popularity_model_predicts_item_mean_rating() -> None:
    user_ids = np.array([1, 1, 2, 2])
    item_ids = np.array([10, 20, 10, 20])
    ratings = np.array([4.0, 2.0, 5.0, 3.0])
    model = PopularityModel().fit(user_ids, item_ids, ratings)

    predictions = model.predict(user_ids, np.array([10, 20]))

    assert predictions == pytest.approx([4.5, 2.5])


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
