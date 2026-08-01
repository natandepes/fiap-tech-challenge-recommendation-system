"""Trains every registered model and prints the cross-model comparison.

Run with: uv run python scripts/compare_models.py (or `make compare`).

This is the target that makes the comparison honest. `make train` runs the
single model named in `configs/train.yaml`; the 5-model table only means
something if all 5 were actually trained on the same data and seed, which
is what this script guarantees on a fresh clone.

Each model is trained through `dvc exp run -S`, so the pipeline stays the
source of truth and `configs/train.yaml` is never hand-edited. DVC writes
the overridden `model_name` into that file, so the original contents are
snapshotted and restored on the way out.
"""

import logging
import os
import subprocess
from pathlib import Path

import mlflow
import yaml

from reco_system.config import Settings
from reco_system.tracking.leaderboard import (
    COMPARISON_MODEL_NAMES,
    collect_metrics_by_model,
    format_table,
    metric_keys_from_config,
)
from reco_system.tracking.promotion import compare_models

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

# `format` drops the "INFO:__main__:" prefix, which otherwise lands on
# the first line of the comparison table and breaks its alignment.
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

TRAIN_CONFIG_PATH = Path("configs/train.yaml")


def _run(command: list[str]) -> None:
    """Runs a subprocess, raising on a non-zero exit code.

    Args:
        command: Argv list to execute.

    Raises:
        subprocess.CalledProcessError: If the command fails.
    """
    logger.info("$ %s", " ".join(command))
    subprocess.run(command, check=True)


def _configured_model() -> str:
    """Reads the `model_name` currently set in `configs/train.yaml`."""
    return yaml.safe_load(TRAIN_CONFIG_PATH.read_text())["model_name"]


def _training_order(configured_model: str) -> list[str]:
    """Orders the models so the configured one trains last.

    Training it last means that once `configs/train.yaml` is restored, the
    workspace artifacts (`dvc.lock`, `models/model.pkl`,
    `models/mlflow_run_id.txt`) already match the restored config, so the
    pipeline is not left out of date, and a follow-up `make promote`
    promotes the model the config actually names.

    An unrecognized `configured_model` simply leaves the default order
    untouched; `_train_every_model` would fail on it anyway.

    Args:
        configured_model: The `model_name` from `configs/train.yaml`.

    Returns:
        Every name in `COMPARISON_MODEL_NAMES`, configured one last.
    """
    others = [name for name in COMPARISON_MODEL_NAMES if name != configured_model]
    if configured_model not in COMPARISON_MODEL_NAMES:
        return others
    return [*others, configured_model]


def _train_every_model(order: list[str]) -> None:
    """Trains each model in turn through the DVC pipeline.

    Args:
        order: Model names to train, in execution order.
    """
    for position, model_name in enumerate(order, start=1):
        logger.info("[%d/%d] Training %s", position, len(order), model_name)
        _run(
            [
                "dvc",
                "exp",
                "run",
                "-S",
                f"{TRAIN_CONFIG_PATH}:model_name={model_name}",
            ]
        )


def _print_leaderboard() -> None:
    """Prints the comparison table built from the runs just logged.

    Raises:
        ValueError: If fewer than two models ended up with a logged run.
    """
    comparison = compare_models(collect_metrics_by_model(metric_keys_from_config()))
    logger.info(
        "Model comparison (best per metric in bold):\n%s", format_table(comparison)
    )


def main() -> None:
    """Trains every registered model and reports how they compare."""
    mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
    original_config = TRAIN_CONFIG_PATH.read_text()
    try:
        _train_every_model(_training_order(_configured_model()))
    finally:
        TRAIN_CONFIG_PATH.write_text(original_config)

    # `--only-changed` hides the columns identical across every experiment
    # (all params but `model_name`, plus every dependency hash), which is
    # what keeps the table narrow enough to read.
    _run(["dvc", "exp", "show", "--no-pager", "--only-changed", "--drop", "Created"])
    _print_leaderboard()


if __name__ == "__main__":
    main()
