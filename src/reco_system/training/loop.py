"""Template Method training loop with early stopping and determinism."""

import random
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TrainingLoop(ABC):
    """Defines the training skeleton, overridable per hook.

    Skeleton: `prepare_data` -> (per epoch: `train_epoch` -> `validate` ->
    `log_metrics` -> `early_stopping_check`) -> `restore_best_weights`.
    """

    def __init__(self, *, epochs: int, patience: int, seed: int) -> None:
        """Stores the hyperparameters shared by every concrete loop.

        Args:
            epochs: Maximum number of epochs to run.
            patience: Epochs without val-loss improvement before stopping.
            seed: Seed applied at the start of `run()`.
        """
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    @abstractmethod
    def prepare_data(self) -> None:
        """Builds the data loader(s) and optimizer for training."""
        raise NotImplementedError

    @abstractmethod
    def train_epoch(self) -> float:
        """Runs one training epoch and returns the mean training loss."""
        raise NotImplementedError

    @abstractmethod
    def validate(self) -> float | None:
        """Returns the validation loss, or None when there is no val data."""
        raise NotImplementedError

    def log_metrics(self, train_loss: float, val_loss: float | None) -> None:
        """Appends the epoch's losses to `self.history`.

        Args:
            train_loss: Mean training loss for the epoch.
            val_loss: Validation loss for the epoch, or None.
        """
        self.history["train_loss"].append(train_loss)
        if val_loss is not None:
            self.history["val_loss"].append(val_loss)

    @abstractmethod
    def early_stopping_check(self, epoch: int, val_loss: float | None) -> bool:
        """Returns True when training should stop after this epoch."""
        raise NotImplementedError

    @abstractmethod
    def restore_best_weights(self) -> None:
        """Restores the best weights seen during training, if any."""
        raise NotImplementedError

    def _seed_everything(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)

    def run(self) -> dict[str, list[float] | int]:
        """Runs the full training skeleton and returns the history dict.

        Returns:
            Dict with `train_loss`, `val_loss` (lists) and `epochs_ran`
            (int, added here; subclasses may add more keys).
        """
        self._seed_everything()
        self.prepare_data()
        epochs_ran = 0
        for epoch in range(self.epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            self.log_metrics(train_loss, val_loss)
            epochs_ran = epoch + 1
            if self.early_stopping_check(epoch, val_loss):
                break
        self.restore_best_weights()
        self.history["epochs_ran"] = epochs_ran
        return self.history


class EmbeddingTrainingLoop(TrainingLoop):
    """Trains an embedding-based nn.Module with Adam + MSE + early stopping."""

    def __init__(
        self,
        *,
        net: nn.Module,
        train_data: tuple[np.ndarray, np.ndarray, np.ndarray],
        val_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        patience: int,
        seed: int,
    ) -> None:
        """Stores the net, data, and hyperparameters for one training run.

        Args:
            net: The nn.Module to train (mutated in place by `run()`).
            train_data: `(user_ids, item_ids, ratings)` training triples.
            val_data: `(user_ids, item_ids, ratings)` validation triples, or
                None to train for a fixed `epochs` with no early stopping.
            epochs: Maximum number of epochs.
            batch_size: Mini-batch size for the training DataLoader.
            learning_rate: Adam learning rate.
            patience: Epochs without val-loss improvement before stopping.
            seed: Seed applied to the net's weight re-initialization
                (see `_reset_net_parameters`) and to the DataLoader
                shuffle order, for bit-for-bit reproducibility.
        """
        super().__init__(epochs=epochs, patience=patience, seed=seed)
        self.net = net
        self.train_data = train_data
        self.val_data = val_data
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.loss_fn = nn.MSELoss()
        self.train_loader: DataLoader | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self._epochs_since_improvement = 0
        self._best_state_dict: dict[str, torch.Tensor] | None = None

    def _reset_net_parameters(self) -> None:
        """Re-initializes `self.net`'s parameters from the seeded RNG.

        The net is constructed by the caller before this loop ever seeds
        anything, so its initial weights depend on whatever ambient global
        RNG state existed at construction time. Re-running each submodule's
        own `reset_parameters()` here (after `_seed_everything()` already
        ran) makes the net's initial weights a pure function of `self.seed`,
        which is required for bit-for-bit determinism across runs.

        Resetting submodules restores *torch's* defaults, which would also
        wipe out any custom initialization the architecture applied in its
        constructor. So an architecture that needs a non-default init
        exposes it as an `init_weights()` hook, re-applied here afterwards
        — that keeps determinism without making custom init impossible.
        """
        for module in self.net.modules():
            reset_fn = getattr(module, "reset_parameters", None)
            if module is not self.net and callable(reset_fn):
                reset_fn()
        init_fn = getattr(self.net, "init_weights", None)
        if callable(init_fn):
            init_fn()

    def prepare_data(self) -> None:
        """Resets net weights from the seed, builds DataLoader and Adam."""
        self._reset_net_parameters()
        user_ids, item_ids, ratings = self.train_data
        dataset = TensorDataset(
            torch.as_tensor(user_ids, dtype=torch.long),
            torch.as_tensor(item_ids, dtype=torch.long),
            torch.as_tensor(ratings, dtype=torch.float32),
        )
        generator = torch.Generator().manual_seed(self.seed)
        self.train_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)

    def _clone_state_dict(self) -> dict[str, torch.Tensor]:
        """Returns a detached, deep-cloned copy of `self.net`'s state dict."""
        return {key: value.clone() for key, value in self.net.state_dict().items()}

    def train_epoch(self) -> float:
        """Runs one epoch of mini-batch Adam/MSE training."""
        self.net.train()
        total_loss, n_batches = 0.0, 0
        for user_batch, item_batch, rating_batch in self.train_loader:
            self.optimizer.zero_grad()
            predictions = self.net(user_batch, item_batch)
            loss = self.loss_fn(predictions, rating_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        return total_loss / n_batches

    def validate(self) -> float | None:
        """Computes the MSE loss over the full validation fold, if any."""
        if self.val_data is None:
            return None
        user_ids, item_ids, ratings = self.val_data
        self.net.eval()
        with torch.no_grad():
            predictions = self.net(
                torch.as_tensor(user_ids, dtype=torch.long),
                torch.as_tensor(item_ids, dtype=torch.long),
            )
            targets = torch.as_tensor(ratings, dtype=torch.float32)
            loss = self.loss_fn(predictions, targets)
        return loss.item()

    def early_stopping_check(self, epoch: int, val_loss: float | None) -> bool:
        """Tracks the best val loss and stops after `patience` epochs flat."""
        if val_loss is None:
            return False
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            self._epochs_since_improvement = 0
            self._best_state_dict = self._clone_state_dict()
        else:
            self._epochs_since_improvement += 1
        return self._epochs_since_improvement >= self.patience

    def restore_best_weights(self) -> None:
        """Loads the best-seen state dict back into `self.net`.

        Only a validated epoch records one, so with no validation fold this
        is a no-op and the net keeps the weights training left it with.
        `prepare_data` used to seed this with the *initial* weights, which
        meant a `val_data=None` run restored its own initialization and
        threw the whole training away.
        """
        if self._best_state_dict is not None:
            self.net.load_state_dict(self._best_state_dict)

    def run(self) -> dict[str, list[float] | int]:
        """Runs training and adds `best_epoch`/`early_stopped` to history."""
        history = super().run()
        history["best_epoch"] = self.best_epoch
        history["early_stopped"] = history["epochs_ran"] < self.epochs
        return history
