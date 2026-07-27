"""Embedding-based neural matrix factorization model (PyTorch)."""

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


class EmbeddingMFModel(RecommenderModel):
    """Neural matrix factorization: dot(user_emb, item_emb) + biases.

    Limitation (cold-start): a user/item index present only in the encoder
    vocabulary (never seen during `fit`) is a valid lookup — `predict()`
    will not raise `IndexError` — but its embedding stays at its random
    initialization, carrying no learned signal.
    """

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
        """Builds the network and stores training hyperparameters.

        Args:
            num_users: Size of the user embedding table (encoder vocabulary
                size, via `known_indices()` — not the train-fold count).
            num_items: Size of the item embedding table, same rationale.
            embedding_dim: Size of each embedding vector.
            epochs: Maximum training epochs, forwarded to the training loop.
            batch_size: Mini-batch size, forwarded to the training loop.
            learning_rate: Adam learning rate, forwarded to the training loop.
            patience: Early-stopping patience, forwarded to the training loop.
            seed: Seed for network init and the training loop's determinism.
        """
        self._epochs = epochs
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._patience = patience
        self._seed = seed
        self._device = torch.device("cpu")
        torch.manual_seed(seed)
        self._net = _EmbeddingNet(num_users, num_items, embedding_dim).to(self._device)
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
