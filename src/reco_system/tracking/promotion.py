"""Pure comparison logic between the embedding model and its baselines."""

# Error metrics are fixed and always "lower is better"; every other metric
# key present in the input (e.g. `hr@{k}`, `ndcg@{k}`, `map@{k}` for
# whatever `k` was configured in `configs/evaluate.yaml`) is treated as
# "higher is better". This keeps the metric-key set decoupled from any
# hardcoded `k` value.
_MIN_IS_BETTER = {"rmse", "mae"}


def _metric_direction(metric: str) -> str:
    """Returns `"min"` for error metrics, `"max"` for everything else."""
    return "min" if metric in _MIN_IS_BETTER else "max"


def compare_models(metrics_by_model: dict[str, dict[str, float]]) -> dict:
    """Picks the winning model per metric, respecting each metric's direction.

    Args:
        metrics_by_model: Mapping of model_name to its metric dict; each
            inner dict must contain the same set of metric keys (`rmse`,
            `mae`, plus the ranking keys for whatever `k` was configured,
            e.g. `hr@10`/`ndcg@10`/`map@10`).

    Returns:
        Dict with `"models"` (the input, unchanged) and
        `"winner_per_metric"` (metric name -> winning model_name).
    """
    all_metrics = {metric for values in metrics_by_model.values() for metric in values}
    winner_per_metric = {}
    for metric in all_metrics:
        candidates = {name: values[metric] for name, values in metrics_by_model.items()}
        winner_per_metric[metric] = (
            min(candidates, key=candidates.get)
            if _metric_direction(metric) == "min"
            else max(candidates, key=candidates.get)
        )
    return {"models": metrics_by_model, "winner_per_metric": winner_per_metric}
