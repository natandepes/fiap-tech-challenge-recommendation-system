"""Adapter that makes the embedding nets servable through MLflow.

Both `_EmbeddingNet` and `_EmbeddingMLPNet` take `forward(user_idx,
item_idx)` — two Long tensors. MLflow's PyTorch flavor calls the module
with a *single* tensor (`self.pytorch_model(input_tensor)`) and, for a
DataFrame payload, casts it to `float32` first. Logging a raw net
therefore produces a registered model that cannot be served: MLflow
rejects the dict input example outright, and any two-column payload would
reach a `forward` expecting two arguments.

`EmbeddingServingNet` bridges that gap, so what lands in the Model
Registry is a model that actually answers a scoring request.
"""

import torch
from torch import nn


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
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(
                f"Expected input of shape (batch, 2) holding (user_idx, "
                f"item_idx) pairs, got {tuple(pairs.shape)}."
            )
        indices = pairs.long()
        return self.net(indices[:, 0], indices[:, 1])
