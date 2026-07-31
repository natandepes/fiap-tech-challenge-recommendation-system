"""Tests for the MLflow serving adapter around the embedding nets."""

import numpy as np
import pytest
import torch

from reco_system.models.embedding import EmbeddingMFModel, EmbeddingMLPModel
from reco_system.models.serving import EmbeddingServingNet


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
