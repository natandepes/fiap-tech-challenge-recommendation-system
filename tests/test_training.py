"""Tests for the training package: validation split and Template Method loop."""

import numpy as np
import torch
from torch import nn

from reco_system.training.loop import EmbeddingTrainingLoop
from reco_system.training.split import split_validation


def test_split_validation_partitions_are_disjoint_and_cover_all_rows() -> None:
    user_ids = np.arange(100)
    item_ids = np.arange(100)
    ratings = np.linspace(0.0, 1.0, 100)

    train_u, train_i, train_r, val_u, val_i, val_r = split_validation(
        user_ids, item_ids, ratings, val_fraction=0.2, seed=42
    )

    assert len(val_u) == 20
    assert len(train_u) == 80
    assert set(train_u.tolist()) & set(val_u.tolist()) == set()
    assert set(train_u.tolist()) | set(val_u.tolist()) == set(range(100))


def test_split_validation_is_reproducible_with_same_seed() -> None:
    user_ids = np.arange(50)
    item_ids = np.arange(50)
    ratings = np.linspace(0.0, 1.0, 50)

    result_a = split_validation(user_ids, item_ids, ratings, val_fraction=0.3, seed=7)
    result_b = split_validation(user_ids, item_ids, ratings, val_fraction=0.3, seed=7)

    for array_a, array_b in zip(result_a, result_b):
        np.testing.assert_array_equal(array_a, array_b)


def _make_net(num_users: int = 5, num_items: int = 5) -> nn.Module:
    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.user_embedding = nn.Embedding(num_users, 4)
            self.item_embedding = nn.Embedding(num_items, 4)
            self.user_bias = nn.Embedding(num_users, 1)
            self.item_bias = nn.Embedding(num_items, 1)
            self.global_bias = nn.Parameter(torch.zeros(1))

        def forward(self, user_idx, item_idx):
            user_vec = self.user_embedding(user_idx)
            item_vec = self.item_embedding(item_idx)
            dot = (user_vec * item_vec).sum(-1)
            bias = (
                self.user_bias(user_idx).squeeze(-1)
                + self.item_bias(item_idx).squeeze(-1)
                + self.global_bias
            )
            return torch.sigmoid(dot + bias)

    return _TinyNet()


def _make_data(n: int = 40, num_users: int = 5, num_items: int = 5):
    rng = np.random.default_rng(0)
    user_ids = rng.integers(0, num_users, size=n)
    item_ids = rng.integers(0, num_items, size=n)
    ratings = rng.uniform(0.0, 1.0, size=n)
    return user_ids, item_ids, ratings


def _make_net_with_init_hook(sentinel: float) -> nn.Module:
    """Builds a net whose `init_weights()` hook sets every embedding weight.

    The sentinel is unreachable by `nn.Embedding.reset_parameters()`, which
    samples N(0, 1) — so seeing it proves the hook ran, and seeing it on
    *every* entry proves the hook ran after the submodule reset.
    """

    class _HookedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.user_embedding = nn.Embedding(5, 4)
            self.item_embedding = nn.Embedding(5, 4)
            self.init_weights()

        def init_weights(self) -> None:
            nn.init.constant_(self.user_embedding.weight, sentinel)
            nn.init.constant_(self.item_embedding.weight, sentinel)

        def forward(self, user_idx, item_idx):
            user_vec = self.user_embedding(user_idx)
            item_vec = self.item_embedding(item_idx)
            return torch.sigmoid((user_vec * item_vec).sum(-1))

    return _HookedNet()


def _prepared_loop(net: nn.Module, seed: int = 42) -> EmbeddingTrainingLoop:
    """Returns a loop that has run `prepare_data()` (and so the net reset)."""
    loop = EmbeddingTrainingLoop(
        net=net,
        train_data=_make_data(),
        val_data=None,
        epochs=1,
        batch_size=8,
        learning_rate=0.01,
        patience=5,
        seed=seed,
    )
    loop._seed_everything()
    loop.prepare_data()
    return loop


def test_embedding_training_loop_runs_fixed_epochs_without_val_data() -> None:
    loop = EmbeddingTrainingLoop(
        net=_make_net(),
        train_data=_make_data(),
        val_data=None,
        epochs=3,
        batch_size=8,
        learning_rate=0.01,
        patience=5,
        seed=42,
    )

    history = loop.run()

    assert history["epochs_ran"] == 3
    assert len(history["train_loss"]) == 3
    assert history["val_loss"] == []
    assert history["early_stopped"] is False


def test_embedding_training_loop_keeps_trained_weights_without_val_data() -> None:
    """Regression: a `val_data=None` run used to restore its own init.

    `prepare_data` seeded `_best_state_dict` with the initial weights, and
    with no validation fold nothing ever replaced it — so
    `restore_best_weights` undid every epoch and returned an untrained net,
    while `history["train_loss"]` still showed a healthy decrease.
    """
    # The net is re-initialized from the seed inside `run()`, so the
    # baseline to compare against is a loop stopped right after that reset.
    initial = _prepared_loop(_make_net(), seed=42).net.user_embedding.weight.clone()

    loop = EmbeddingTrainingLoop(
        net=_make_net(),
        train_data=_make_data(),
        val_data=None,
        epochs=20,
        batch_size=8,
        learning_rate=0.05,
        patience=5,
        seed=42,
    )
    history = loop.run()

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert not torch.allclose(loop.net.user_embedding.weight, initial)


def test_embedding_training_loop_early_stopping_restores_best_weights() -> None:
    train_data = _make_data(n=60)
    val_data = _make_data(n=20)

    loop = EmbeddingTrainingLoop(
        net=_make_net(),
        train_data=train_data,
        val_data=val_data,
        epochs=200,
        batch_size=8,
        learning_rate=0.05,
        patience=2,
        seed=42,
    )

    history = loop.run()

    assert history["epochs_ran"] < 200
    assert history["early_stopped"] is True
    assert len(history["val_loss"]) == history["epochs_ran"]
    assert history["best_epoch"] <= history["epochs_ran"] - 1


def test_prepare_data_reapplies_the_init_weights_hook() -> None:
    """Regression: the submodule reset used to wipe out any custom init.

    `_reset_net_parameters` calls `reset_parameters()` on every submodule,
    which restores torch's defaults over whatever the constructor did. That
    silently disabled `_EmbeddingNet`'s de-saturating init — the model kept
    training from N(0, 1) and scored at the `random` baseline, with no test
    or lint failure to show for it.
    """
    sentinel = 0.123
    loop = _prepared_loop(_make_net_with_init_hook(sentinel))

    torch.testing.assert_close(
        loop.net.user_embedding.weight,
        torch.full_like(loop.net.user_embedding.weight, sentinel),
    )
    torch.testing.assert_close(
        loop.net.item_embedding.weight,
        torch.full_like(loop.net.item_embedding.weight, sentinel),
    )


def test_prepare_data_still_resets_a_net_without_the_init_hook() -> None:
    """The hook is optional: nets without one keep the seeded reset."""
    net = _make_net()
    with torch.no_grad():
        net.user_embedding.weight.fill_(99.0)

    loop = _prepared_loop(net)

    assert not torch.allclose(
        loop.net.user_embedding.weight,
        torch.full_like(loop.net.user_embedding.weight, 99.0),
    )


def test_prepare_data_reset_makes_init_a_pure_function_of_the_seed() -> None:
    """Nets built under different ambient RNG converge on the same weights."""
    torch.manual_seed(1)
    state_a = _prepared_loop(_make_net(), seed=7).net.state_dict()
    torch.manual_seed(2)
    state_b = _prepared_loop(_make_net(), seed=7).net.state_dict()

    for key in state_a:
        torch.testing.assert_close(state_a[key], state_b[key], rtol=0, atol=0)


def test_embedding_training_loop_is_bitwise_deterministic_with_same_seed() -> None:
    train_data = _make_data()
    val_data = _make_data(n=10)

    def run_once():
        loop = EmbeddingTrainingLoop(
            net=_make_net(),
            train_data=train_data,
            val_data=val_data,
            epochs=5,
            batch_size=8,
            learning_rate=0.01,
            patience=5,
            seed=123,
        )
        loop.run()
        return loop.net.state_dict()

    state_a = run_once()
    state_b = run_once()

    for key in state_a:
        torch.testing.assert_close(state_a[key], state_b[key], rtol=0, atol=0)
