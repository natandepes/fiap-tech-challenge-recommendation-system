"""Embedding-based neural recommendation models (PyTorch).

Two architectures share the same training plumbing (`_BaseEmbeddingModel`):

- `EmbeddingMFModel` — neural matrix factorization: the score is the dot
  product of the user/item embeddings plus learned biases.
- `EmbeddingMLPModel` — the embeddings are concatenated and scored by a
  dense MLP head, so the interaction between user and item is learned by
  hidden layers instead of being fixed to a dot product.
"""

from typing import Self

import numpy as np
import torch
from torch import nn

from reco_system.models.base import RecommenderModel
from reco_system.training.loop import EmbeddingTrainingLoop


class _EmbeddingNet(nn.Module):
    """User/item embeddings + biases, scored via dot product + sigmoid."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int) -> None:
        """Builds the embedding tables sized to the full encoder vocabulary.

        Args:
            num_users: Number of rows in the user embedding table.
            num_items: Number of rows in the item embedding table.
            embedding_dim: Size of each embedding vector.
        """
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.init_weights()

    def init_weights(self) -> None:
        """Shrinks the embedding init so the sigmoid does not start saturated.

        `nn.Embedding` defaults to N(0, 1), so with `embedding_dim=32` the
        dot product starts at std ~5.7 and ~41% of pairs land beyond
        sigmoid's 0.01/0.99 tails. Paired with `MSELoss`, those pairs
        contribute a near-zero gradient and the model never leaves its
        initialization — it scored at the `random` baseline before this.
        The MLP head (`_EmbeddingMLPNet`) never had the problem: `Linear`
        inits to +/-1/sqrt(fan_in), which keeps the pre-activation small.

        Named `init_weights` (not `_init_weights`) because
        `EmbeddingTrainingLoop._reset_net_parameters` re-applies it by name
        after resetting the submodules to torch's defaults.
        """
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Scores each (user, item) pair in [0, 1].

        Args:
            user_idx: LongTensor of encoded user indices, shape (batch,).
            item_idx: LongTensor of encoded item indices, shape (batch,).

        Returns:
            FloatTensor of scores in [0, 1], shape (batch,).
        """
        dot = (self.user_embedding(user_idx) * self.item_embedding(item_idx)).sum(-1)
        bias = (
            self.user_bias(user_idx).squeeze(-1)
            + self.item_bias(item_idx).squeeze(-1)
            + self.global_bias
        )
        return torch.sigmoid(dot + bias)


class _EmbeddingMLPNet(nn.Module):
    """User/item embeddings concatenated, scored by a dense MLP head.

    Unlike `_EmbeddingNet`, the user-item interaction is not fixed to a dot
    product: the concatenated embeddings pass through
    `Linear -> ReLU -> Linear`, so the network can learn a non-linear
    interaction. This is the "MLP over the concatenation of embeddings"
    architecture — embedding-based *and* an MLP, not one instead of the other.
    """

    def __init__(
        self, num_users: int, num_items: int, embedding_dim: int, hidden_dim: int
    ) -> None:
        """Builds the embedding tables and the dense head.

        Args:
            num_users: Number of rows in the user embedding table.
            num_items: Number of rows in the item embedding table.
            embedding_dim: Size of each embedding vector.
            hidden_dim: Width of the MLP's hidden layer.
        """
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """Scores each (user, item) pair in [0, 1].

        Args:
            user_idx: LongTensor of encoded user indices, shape (batch,).
            item_idx: LongTensor of encoded item indices, shape (batch,).

        Returns:
            FloatTensor of scores in [0, 1], shape (batch,).
        """
        features = torch.cat(
            (self.user_embedding(user_idx), self.item_embedding(item_idx)), dim=-1
        )
        return torch.sigmoid(self.mlp(features)).squeeze(-1)


class _BaseEmbeddingModel(RecommenderModel):
    """Training/prediction plumbing shared by the embedding architectures.

    Subclasses build the concrete `nn.Module` and hand it to `__init__`;
    everything else (early-stopped training via `EmbeddingTrainingLoop`,
    no-grad prediction, MLflow-facing `net` property) is inherited.

    Limitation (cold-start): a user/item index present only in the encoder
    vocabulary (never seen during `fit`) is a valid lookup — `predict()`
    will not raise `IndexError` — but its embedding stays at its random
    initialization, carrying no learned signal.
    """

    def __init__(
        self,
        net: nn.Module,
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        patience: int,
        seed: int,
    ) -> None:
        """Stores the network and the training hyperparameters.

        Args:
            net: The architecture to train, built by the subclass.
            epochs: Maximum training epochs, forwarded to the training loop.
            batch_size: Mini-batch size, forwarded to the training loop.
            learning_rate: Adam learning rate, forwarded to the training loop.
            patience: Early-stopping patience, forwarded to the training loop.
            seed: Seed for the training loop's determinism.
        """
        self._epochs = epochs
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._patience = patience
        self._seed = seed
        self._device = torch.device("cpu")
        self._net = net.to(self._device)
        self.training_history: dict[str, list[float] | int] = {}

    @property
    def net(self) -> nn.Module:
        """The underlying nn.Module (used by `mlflow.pytorch.log_model`)."""
        return self._net

    def fit(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        ratings: np.ndarray,
        *,
        val_user_ids: np.ndarray | None = None,
        val_item_ids: np.ndarray | None = None,
        val_ratings: np.ndarray | None = None,
    ) -> Self:
        """Trains the network via a local `EmbeddingTrainingLoop`.

        Args:
            user_ids: Train user indices, shape (n_samples,).
            item_ids: Train item indices, shape (n_samples,).
            ratings: Train ratings in [0, 1], shape (n_samples,).
            val_user_ids: Validation user indices, or None to train for a
                fixed `epochs` with no early stopping.
            val_item_ids: Validation item indices, or None.
            val_ratings: Validation ratings, or None.

        Returns:
            self.
        """
        val_data = None
        if val_user_ids is not None:
            val_data = (val_user_ids, val_item_ids, val_ratings)
        loop = EmbeddingTrainingLoop(
            net=self._net,
            train_data=(user_ids, item_ids, ratings),
            val_data=val_data,
            epochs=self._epochs,
            batch_size=self._batch_size,
            learning_rate=self._learning_rate,
            patience=self._patience,
            seed=self._seed,
        )
        self.training_history = loop.run()
        return self

    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Runs a no-grad forward pass in eval mode.

        Args:
            user_ids: Array of encoded user indices, shape (n_samples,).
            item_ids: Array of encoded item indices, shape (n_samples,).

        Returns:
            Array of scores in [0, 1], shape (n_samples,).
        """
        self._net.eval()
        with torch.no_grad():
            scores = self._net(
                torch.as_tensor(user_ids, dtype=torch.long, device=self._device),
                torch.as_tensor(item_ids, dtype=torch.long, device=self._device),
            )
        return scores.cpu().numpy()


class EmbeddingMFModel(_BaseEmbeddingModel):
    """Neural matrix factorization: dot(user_emb, item_emb) + biases."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        *,
        embedding_dim: int = 32,
        epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        """Builds the dot-product network and stores its hyperparameters.

        Args:
            num_users: Size of the user embedding table (encoder vocabulary
                size, via `known_indices()` — not the train-fold count).
            num_items: Size of the item embedding table, same rationale.
            embedding_dim: Size of each embedding vector.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.
            learning_rate: Adam learning rate.
            patience: Early-stopping patience.
            seed: Seed for network init and the training loop's determinism.
        """
        torch.manual_seed(seed)
        super().__init__(
            _EmbeddingNet(num_users, num_items, embedding_dim),
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            seed=seed,
        )


class EmbeddingMLPModel(_BaseEmbeddingModel):
    """Embeddings concatenated and scored by a dense MLP head."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        *,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 0.001,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        """Builds the MLP-head network and stores its hyperparameters.

        Args:
            num_users: Size of the user embedding table (encoder vocabulary
                size, via `known_indices()` — not the train-fold count).
            num_items: Size of the item embedding table, same rationale.
            embedding_dim: Size of each embedding vector.
            hidden_dim: Width of the MLP's hidden layer.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.
            learning_rate: Adam learning rate.
            patience: Early-stopping patience.
            seed: Seed for network init and the training loop's determinism.
        """
        torch.manual_seed(seed)
        super().__init__(
            _EmbeddingMLPNet(num_users, num_items, embedding_dim, hidden_dim),
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            seed=seed,
        )
