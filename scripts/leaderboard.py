"""Prints the model comparison from MLflow, without touching the Registry.

Run with: uv run python scripts/leaderboard.py (or `make leaderboard`).

Read-only counterpart to `make promote`: same table, no registration, no
stage transition, nothing written to disk. Use it to inspect where the
models stand before deciding whether to promote.

Reports the most recent run per model, so it reflects whatever is in
`mlruns/`; run `make compare` first if you want all 5 trained from the
same pipeline state.
"""

import logging
import os

import mlflow

from reco_system.config import Settings
from reco_system.tracking.leaderboard import (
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


def main() -> None:
    """Prints the cross-model comparison built from the logged MLflow runs.

    Raises:
        ValueError: If fewer than two models have a logged run.
    """
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    comparison = compare_models(collect_metrics_by_model(metric_keys_from_config()))
    logger.info(
        "Model comparison (best per metric in bold):\n%s", format_table(comparison)
    )
    logger.info("Registry untouched; run `make promote` to register a model.")


if __name__ == "__main__":
    main()
