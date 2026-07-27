"""Tests for the Strategy pattern preprocessing implementations."""

import numpy as np
import pytest

from reco_system.features.encoders import CategoricalIdEncoder
from reco_system.features.scalers import MinMaxRatingScaler


def test_categorical_id_encoder_maps_known_ids_to_contiguous_indices() -> None:
    encoder = CategoricalIdEncoder()
    encoder.fit(np.array([30, 10, 20, 10]))

    result = encoder.transform(np.array([10, 20, 30]))

    assert set(result.tolist()) == {0, 1, 2}
    assert len(set(result.tolist())) == 3


def test_categorical_id_encoder_is_consistent_across_calls() -> None:
    encoder = CategoricalIdEncoder()
    encoder.fit(np.array([5, 6, 7]))

    first_call = encoder.transform(np.array([5, 6, 7]))
    second_call = encoder.transform(np.array([5, 6, 7]))

    np.testing.assert_array_equal(first_call, second_call)


def test_categorical_id_encoder_raises_key_error_on_unseen_id() -> None:
    encoder = CategoricalIdEncoder()
    encoder.fit(np.array([1, 2, 3]))

    with pytest.raises(KeyError, match="999"):
        encoder.transform(np.array([999]))


def test_min_max_rating_scaler_normalizes_to_zero_one_range() -> None:
    scaler = MinMaxRatingScaler()
    scaler.fit(np.array([1.0, 3.0, 5.0]))

    result = scaler.transform(np.array([1.0, 3.0, 5.0]))

    np.testing.assert_allclose(result, [0.0, 0.5, 1.0])


def test_min_max_rating_scaler_raises_runtime_error_before_fit() -> None:
    scaler = MinMaxRatingScaler()

    with pytest.raises(RuntimeError, match="fit"):
        scaler.transform(np.array([1.0, 2.0]))


def test_categorical_id_encoder_known_indices_returns_full_vocabulary() -> None:
    encoder = CategoricalIdEncoder()
    encoder.fit(np.array([30, 10, 20, 10]))

    result = encoder.known_indices()

    np.testing.assert_array_equal(result, [0, 1, 2])


def test_min_max_rating_scaler_inverse_transform_round_trips() -> None:
    scaler = MinMaxRatingScaler()
    original = np.array([1.0, 3.0, 5.0])
    scaler.fit(original)

    scaled = scaler.transform(original)
    restored = scaler.inverse_transform(scaled)

    np.testing.assert_allclose(restored, original)


def test_min_max_rating_scaler_inverse_transform_raises_before_fit() -> None:
    scaler = MinMaxRatingScaler()

    with pytest.raises(RuntimeError, match="fit"):
        scaler.inverse_transform(np.array([0.0, 1.0]))
