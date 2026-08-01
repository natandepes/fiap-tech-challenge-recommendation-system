"""Collects the cross-model comparison from MLflow runs and formats it.

Splits the MLflow-facing half of the comparison away from
`reco_system.tracking.promotion`, which stays pure (no I/O). Shared by
`scripts/promote_model.py`, `scripts/leaderboard.py` and
`scripts/compare_models.py`, so all three report the same table.
"""

from pathlib import Path

import mlflow
import yaml

from reco_system.models.factory import NEURAL_MODEL_NAMES
from reco_system.tracking.mlflow_utils import EXPERIMENT_NAME

#: Scikit-learn baselines the embedding architectures are measured against.
BASELINE_MODEL_NAMES = ("popularity", "random", "svd_nmf")

#: Every model the comparison reports on, baselines first so the table
#: reads bottom-up from the naive references to the neural architectures.
COMPARISON_MODEL_NAMES = (*BASELINE_MODEL_NAMES, *NEURAL_MODEL_NAMES)


def metric_keys(k: int) -> tuple[str, ...]:
    """Builds the metric-key tuple for the ranking cutoff `k`.

    Args:
        k: The ranking cutoff from `configs/evaluate.yaml`, matching what
            `evaluate_stage.py` used to compute/log `hr@{k}`/`ndcg@{k}`/
            `map@{k}`.

    Returns:
        Tuple `("rmse", "mae", f"hr@{k}", f"ndcg@{k}", f"map@{k}")`.
    """
    return ("rmse", "mae", f"hr@{k}", f"ndcg@{k}", f"map@{k}")


def metric_keys_from_config(
    config_path: Path = Path("configs/evaluate.yaml"),
) -> tuple[str, ...]:
    """Reads the ranking cutoff from the evaluate config and builds its keys.

    Args:
        config_path: Path to the evaluate stage's YAML config.

    Returns:
        The metric-key tuple for the configured `k`.
    """
    with open(config_path) as config_file:
        return metric_keys(yaml.safe_load(config_file)["k"])


def _mlflow_safe_name(metric_name: str) -> str:
    """Rewrites a metric name to match how `evaluate_stage.py` logged it.

    MLflow metric names may not contain `@` (used in `hr@10`, `ndcg@10`,
    `map@10`), so `evaluate_stage.py` logs those as `hr_at_10` etc. This
    mirrors that same rewrite so lookups hit the right MLflow column.
    """
    return metric_name.replace("@", "_at_")


def _load_run_metrics(
    model_name: str, keys: tuple[str, ...]
) -> dict[str, float] | None:
    """Fetches the most recent run's metrics for a given `model_name`.

    Args:
        model_name: The `model_name` param to filter runs by (e.g.
            `"embedding"`, `"popularity"`).
        keys: Metric keys to fetch, as produced by `metric_keys(k)`.

    Returns:
        Dict of metric -> value, or `None` if no matching run exists.
    """
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string=f"params.model_name = '{model_name}'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None
    row = runs.iloc[0]
    return {metric: row[f"metrics.{_mlflow_safe_name(metric)}"] for metric in keys}


def collect_metrics_by_model(keys: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Collects the latest run's metrics for every model in the comparison.

    Models with no logged run are omitted; `compare_models` is what refuses
    a table too thin to be a real comparison.

    Args:
        keys: Metric keys to fetch, as produced by `metric_keys(k)`.

    Returns:
        Mapping of model_name -> metric dict, for every model that has a
        logged run.
    """
    metrics_by_model = {}
    for model_name in COMPARISON_MODEL_NAMES:
        model_metrics = _load_run_metrics(model_name, keys)
        if model_metrics is not None:
            metrics_by_model[model_name] = model_metrics
    return metrics_by_model


def _format_cell(value: float, is_winner: bool) -> str:
    """Renders one metric value, bolded when it wins its column."""
    text = f"{value:.4f}"
    return f"**{text}**" if is_winner else text


def _pad(cell: str, width: int, is_first_column: bool) -> str:
    """Pads one cell to `width`: model names left, metric values right."""
    return cell.ljust(width) if is_first_column else cell.rjust(width)


def format_table(comparison: dict) -> str:
    """Renders a `compare_models` result as a Markdown table.

    Columns are padded to a common width so the table is readable as plain
    text in a terminal, which is where all three CLI scripts show it. The
    padding is whitespace only, so the result stays valid Markdown and can
    still be pasted into the README or the Model Card.

    Args:
        comparison: The dict returned by
            `reco_system.tracking.promotion.compare_models`.

    Returns:
        A Markdown table, one row per model, with the winning value of
        each metric in bold and every column aligned.
    """
    models = comparison["models"]
    winners = comparison["winner_per_metric"]
    columns = list(next(iter(models.values())))

    header = ["Model", *columns]
    body = [
        [name, *[_format_cell(values[key], winners[key] == name) for key in columns]]
        for name, values in models.items()
    ]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]

    rows = [
        "| "
        + " | ".join(_pad(c, widths[i], i == 0) for i, c in enumerate(header))
        + " |",
        "|" + "|".join("-" * (width + 2) for width in widths) + "|",
    ]
    rows.extend(
        "| " + " | ".join(_pad(c, widths[i], i == 0) for i, c in enumerate(row)) + " |"
        for row in body
    )
    return "\n".join(rows)
