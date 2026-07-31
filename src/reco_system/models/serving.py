"""Adapters that make the recommendation models servable through MLflow.

Both adapters expose the same payload — a `(batch, 2)` array of
`(user_idx, item_idx)` pairs — so every logged model answers a scoring
request the same way, whichever flavor it was logged under.

`EmbeddingServingNet` covers the PyTorch flavor. Both `_EmbeddingNet` and
`_EmbeddingMLPNet` take `forward(user_idx, item_idx)` — two Long tensors.
MLflow's PyTorch flavor calls the module with a *single* tensor
(`self.pytorch_model(input_tensor)`) and, for a DataFrame payload, casts
it to `float32` first. Logging a raw net therefore produces a registered
model that cannot be served: MLflow rejects the dict input example
outright, and any two-column payload would reach a `forward` expecting
two arguments.

`BaselineServingModel` covers the scikit-learn baselines, which have no
native MLflow flavor of their own — they are plain `RecommenderModel`
implementations, so `pyfunc` is what turns them into a logged model that
carries a signature and a pinned environment.
"""

import mlflow
import numpy as np
import torch
from mlflow.pyfunc import PythonModelContext
from torch import nn

from reco_system.models.base import RecommenderModel


def _check_pair_shape(shape: tuple[int, ...]) -> None:
    """Rejects a payload that is not a batch of (user, item) index pairs.

    Shared by both adapters so a malformed request fails the same way
    whichever flavor served it.

    Args:
        shape: Shape of the received payload.

    Raises:
        ValueError: If `shape` is not 2-D with exactly 2 columns.
    """
    if len(shape) != 2 or shape[1] != 2:
        raise ValueError(
            f"Expected input of shape (batch, 2) holding (user_idx, "
            f"item_idx) pairs, got {tuple(shape)}."
        )


class EmbeddingServingNet(nn.Module):
    """Wraps a two-argument embedding net behind MLflow's single-tensor call.

    Attributes:
        net: The wrapped architecture, called as `net(user_idx, item_idx)`.
    """

    def __init__(self, net: nn.Module) -> None:
        """Stores the network to adapt.

        Args:
            net: An embedding net whose `forward` takes `(user_idx,
                item_idx)` as two Long tensors.
        """
        super().__init__()
        self.net = net

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        """Scores a batch of (user, item) index pairs.

        Args:
            pairs: Tensor of shape `(batch, 2)`, column 0 the encoded user
                index and column 1 the encoded item index. Any numeric
                dtype is accepted — MLflow casts DataFrame payloads to
                float, so the columns are cast back to Long here.

        Returns:
            FloatTensor of scores in [0, 1], shape `(batch,)`.

        Raises:
            ValueError: If `pairs` is not a 2-column 2-D tensor.
        """
        _check_pair_shape(tuple(pairs.shape))
        indices = pairs.long()
        return self.net(indices[:, 0], indices[:, 1])


class BaselineServingModel(mlflow.pyfunc.PythonModel):
    """Wraps a fitted baseline behind MLflow's `pyfunc` calling convention.

    The baselines are ordinary `RecommenderModel` objects, not estimators
    of a flavor MLflow knows how to log on its own — `NMFModel` holds the
    factor matrices rather than the `sklearn.decomposition.NMF` it fitted
    them with. `pyfunc` is what gives them a logged model with a recorded
    signature and environment, so a run's headline metric can be
    reproduced without the `reco_system` package on hand to unpickle
    `model.pkl` and guess its interface.

    Attributes:
        model: The fitted baseline this adapter scores through.
    """

    def __init__(self, model: RecommenderModel) -> None:
        """Stores the fitted baseline to serve.

        Args:
            model: Any fitted `RecommenderModel`.
        """
        self.model = model

    # `model_input` is deliberately left unannotated: MLflow only accepts a
    # `list[...]` hint there, which declares a per-instance `predict`, and
    # this one scores a whole `(batch, 2)` batch. Annotating it makes
    # MLflow warn twice and try to infer a signature that contradicts the
    # explicit one passed at log time. Every other parameter is annotated.
    def predict(
        self,
        context: PythonModelContext | None,
        model_input,
        params: dict | None = None,
    ) -> np.ndarray:
        """Scores a batch of (user, item) index pairs.

        Args:
            context: MLflow's `PythonModelContext`; unused, no artifacts
                are resolved at inference time.
            model_input: Array-like of shape `(batch, 2)`, column 0 the
                encoded user index and column 1 the encoded item index.
                MLflow casts DataFrame payloads to float, so the columns
                are cast back to integers here.
            params: MLflow's inference params; unused.

        Returns:
            Array of predicted ratings, shape `(batch,)`.

        Raises:
            ValueError: If `model_input` is not a 2-column 2-D array.
        """
        del context, params
        pairs = np.asarray(model_input)
        _check_pair_shape(pairs.shape)
        indices = pairs.astype(np.int64)
        return self.model.predict(indices[:, 0], indices[:, 1])
