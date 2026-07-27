"""Pure comparison logic between the embedding model and its baselines."""

METRIC_DIRECTIONS = {
    "rmse": "min",
    "mae": "min",
    "hr@10": "max",
    "ndcg@10": "max",
    "map@10": "max",
}


def compare_models(metrics_by_model: dict[str, dict[str, float]]) -> dict:
    """Picks the winning model per metric, respecting each metric's direction.

    Args:
        metrics_by_model: Mapping of model_name to its metric dict; each
            inner dict must contain the 5 keys in `METRIC_DIRECTIONS`.

    Returns:
        Dict with `"models"` (the input, unchanged) and
        `"winner_per_metric"` (metric name -> winning model_name).
    """
    winner_per_metric = {}
    for metric, direction in METRIC_DIRECTIONS.items():
        candidates = {name: values[metric] for name, values in metrics_by_model.items()}
        winner_per_metric[metric] = (
            min(candidates, key=candidates.get)
            if direction == "min"
            else max(candidates, key=candidates.get)
        )
    return {"models": metrics_by_model, "winner_per_metric": winner_per_metric}
