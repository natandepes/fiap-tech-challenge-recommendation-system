"""Tests for the MLflow serving adapters around the recommendation models."""

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.models import infer_signature

from reco_system.models.baselines import NMFModel, PopularityModel
from reco_system.models.embedding import EmbeddingMFModel, EmbeddingMLPModel
from reco_system.models.factory import NEURAL_MODEL_NAMES, SERVABLE_MODEL_NAMES
from reco_system.models.serving import BaselineServingModel, EmbeddingServingNet


@pytest.fixture(params=[EmbeddingMFModel, EmbeddingMLPModel])
def fitted_model(request):
    """A briefly-fitted model of each embedding architecture."""
    model = request.param(num_users=10, num_items=8, embedding_dim=4, epochs=1, seed=42)
    rng = np.random.default_rng(42)
    return model.fit(
        rng.integers(0, 10, 40),
        rng.integers(0, 8, 40),
        rng.random(40).astype("float32"),
    )


def test_serving_net_matches_the_wrapped_model(fitted_model) -> None:
    user_ids, item_ids = np.array([1, 2, 3]), np.array([4, 5, 6])
    pairs = torch.tensor(np.stack([user_ids, item_ids], axis=1))

    served = EmbeddingServingNet(fitted_model.net)(pairs).detach().numpy()

    np.testing.assert_allclose(
        served, fitted_model.predict(user_ids, item_ids), rtol=1e-6
    )


def test_serving_net_accepts_the_float_payload_mlflow_sends(fitted_model) -> None:
    # MLflow casts a DataFrame request body to float32 before calling the
    # module, so the adapter must cast the indices back to Long itself.
    pairs = torch.tensor([[1, 4], [2, 5]])
    net = EmbeddingServingNet(fitted_model.net)

    as_float = net(pairs.to(torch.float32)).detach().numpy()

    np.testing.assert_allclose(as_float, net(pairs).detach().numpy(), rtol=1e-6)


@pytest.mark.parametrize("bad", [torch.zeros(3), torch.zeros((3, 4))])
def test_serving_net_rejects_a_malformed_payload(fitted_model, bad) -> None:
    with pytest.raises(ValueError, match=r"shape \(batch, 2\)"):
        EmbeddingServingNet(fitted_model.net)(bad)


@pytest.fixture(params=[PopularityModel, NMFModel])
def fitted_baseline(request):
    """A fitted instance of each *servable* baseline.

    `RandomModel` is absent by design: it is excluded from
    `SERVABLE_MODEL_NAMES`, so no adapter ever wraps it.
    """
    rng = np.random.default_rng(42)
    user_ids = rng.integers(0, 10, 40)
    item_ids = rng.integers(0, 8, 40)
    return request.param().fit(user_ids, item_ids, rng.random(40))


def test_only_deterministic_models_are_servable() -> None:
    # A served model has to be able to reproduce its own logged metrics,
    # which `RandomModel` cannot: its RNG advances on every call.
    assert "random" not in SERVABLE_MODEL_NAMES
    assert set(NEURAL_MODEL_NAMES) <= set(SERVABLE_MODEL_NAMES)


def test_baseline_serving_model_matches_the_wrapped_model(fitted_baseline) -> None:
    user_ids, item_ids = np.array([1, 2, 3]), np.array([4, 5, 6])
    pairs = np.stack([user_ids, item_ids], axis=1)

    served = BaselineServingModel(fitted_baseline).predict(None, pairs)

    np.testing.assert_allclose(
        served, fitted_baseline.predict(user_ids, item_ids), rtol=1e-6
    )


def test_baseline_serving_model_accepts_the_float_payload_mlflow_sends(
    fitted_baseline,
) -> None:
    # MLflow hands a DataFrame request body to `predict`, with the integer
    # index columns widened to float, so the adapter must cast them back.
    pairs = pd.DataFrame({"user_idx": [1.0, 2.0], "item_idx": [4.0, 5.0]})

    served = BaselineServingModel(fitted_baseline).predict(None, pairs)

    assert served.shape == (2,)
    assert np.isfinite(served).all()


@pytest.mark.parametrize("bad", [np.zeros(3), np.zeros((3, 4))])
def test_baseline_serving_model_rejects_a_malformed_payload(
    fitted_baseline, bad
) -> None:
    with pytest.raises(ValueError, match=r"shape \(batch, 2\)"):
        BaselineServingModel(fitted_baseline).predict(None, bad)


def test_logged_baseline_round_trips_through_mlflow(tmp_path, monkeypatch) -> None:
    """The adapter passing unit tests is not proof the logged model loads.

    Logging a `pyfunc` is where the signature, the input example and the
    inferred environment are actually exercised — so this scores the model
    the way a serving request would, after a real log/load round trip.
    """
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(f"file://{tmp_path}")
    # A fresh file store has no default experiment, and MLflow caches the
    # active one across tests, so name it rather than relying on ID 0.
    mlflow.set_experiment("serving-round-trip")
    rng = np.random.default_rng(42)
    user_ids, item_ids = rng.integers(0, 10, 40), rng.integers(0, 8, 40)
    model = NMFModel(n_components=2).fit(user_ids, item_ids, rng.random(40))
    example = np.stack([user_ids[:5], item_ids[:5]], axis=1).astype(np.int64)

    with mlflow.start_run():
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=BaselineServingModel(model),
            signature=infer_signature(
                example, model.predict(user_ids[:5], item_ids[:5])
            ),
            input_example=example,
        )

    served = mlflow.pyfunc.load_model(info.model_uri).predict(example)

    np.testing.assert_allclose(
        served, model.predict(user_ids[:5], item_ids[:5]), rtol=1e-6
    )
