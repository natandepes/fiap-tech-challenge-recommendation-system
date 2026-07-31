"""Pure comparison logic between the embedding model and its baselines."""

# Error metrics are fixed and always "lower is better"; every other metric
# key present in the input (e.g. `hr@{k}`, `ndcg@{k}`, `map@{k}` for
# whatever `k` was configured in `configs/evaluate.yaml`) is treated as
# "higher is better". This keeps the metric-key set decoupled from any
# hardcoded `k` value.
_MIN_IS_BETTER = {"rmse", "mae"}

#: A single model beating nobody is not a comparison. Anything below this
#: is refused rather than silently reported as a clean sweep.
MIN_MODELS_FOR_COMPARISON = 2


def _metric_direction(metric: str) -> str:
    """Returns `"min"` for error metrics, `"max"` for everything else."""
    return "min" if metric in _MIN_IS_BETTER else "max"


def _reject_thin_comparison(metrics_by_model: dict[str, dict[str, float]]) -> None:
    """Refuses a comparison with too few models to mean anything.

    Args:
        metrics_by_model: The comparison input, keyed by model_name.

    Raises:
        ValueError: If fewer than `MIN_MODELS_FOR_COMPARISON` models are
            present.
    """
    if len(metrics_by_model) >= MIN_MODELS_FOR_COMPARISON:
        return
    found = ", ".join(metrics_by_model) or "none"
    raise ValueError(
        f"Cannot compare {len(metrics_by_model)} model(s) (found: {found}); "
        f"at least {MIN_MODELS_FOR_COMPARISON} are required. A lone model "
        "wins every metric by default, which is not a result. Run `make "
        "compare` to train every registered model first."
    )


def compare_models(metrics_by_model: dict[str, dict[str, float]]) -> dict:
    """Picks the winning model per metric, respecting each metric's direction.

    Args:
        metrics_by_model: Mapping of model_name to its metric dict; each
            inner dict must contain the same set of metric keys (`rmse`,
            `mae`, plus the ranking keys for whatever `k` was configured,
            e.g. `hr@10`/`ndcg@10`/`map@10`). At least
            `MIN_MODELS_FOR_COMPARISON` entries are required.

    Returns:
        Dict with `"models"` (the input, unchanged) and
        `"winner_per_metric"` (metric name -> winning model_name).

    Raises:
        ValueError: If fewer than `MIN_MODELS_FOR_COMPARISON` models are
            given.
    """
    _reject_thin_comparison(metrics_by_model)
    # `dict.fromkeys` and not a set: set iteration order for strings shifts
    # with each interpreter's hash seed, which reordered the keys of the
    # versioned `docs/promotion-comparison.json` on every promotion — a diff
    # that looked like a result change and never was.
    all_metrics = list(
        dict.fromkeys(
            metric for values in metrics_by_model.values() for metric in values
        )
    )
    winner_per_metric = {}
    for metric in all_metrics:
        candidates = {name: values[metric] for name, values in metrics_by_model.items()}
        winner_per_metric[metric] = (
            min(candidates, key=candidates.get)
            if _metric_direction(metric) == "min"
            else max(candidates, key=candidates.get)
        )
    return {"models": metrics_by_model, "winner_per_metric": winner_per_metric}
