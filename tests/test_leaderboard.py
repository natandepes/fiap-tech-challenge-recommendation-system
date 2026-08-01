"""Tests for the MLflow-facing comparison collection and table rendering."""

from reco_system.tracking.leaderboard import (
    COMPARISON_MODEL_NAMES,
    format_table,
    metric_keys,
    metric_keys_from_config,
)
from reco_system.tracking.promotion import compare_models


def test_metric_keys_follows_the_configured_cutoff() -> None:
    assert metric_keys(20) == ("rmse", "mae", "hr@20", "ndcg@20", "map@20")


def test_metric_keys_from_config_reads_k_from_the_yaml(tmp_path) -> None:
    config_path = tmp_path / "evaluate.yaml"
    config_path.write_text("k: 5\nn_negatives: 99\nseed: 42\n")

    assert metric_keys_from_config(config_path) == (
        "rmse",
        "mae",
        "hr@5",
        "ndcg@5",
        "map@5",
    )


def test_comparison_covers_every_registered_model() -> None:
    assert set(COMPARISON_MODEL_NAMES) == {
        "popularity",
        "random",
        "svd_nmf",
        "embedding",
        "embedding_mlp",
    }


def test_format_table_bolds_the_winner_of_each_column() -> None:
    comparison = compare_models(
        {
            "popularity": {"rmse": 1.0, "hr@10": 0.1},
            "embedding": {"rmse": 0.9, "hr@10": 0.4},
        }
    )

    table = format_table(comparison)

    # Columns are padded to a common width: model names left-aligned,
    # metric values right-aligned under headers narrower than the cells.
    lines = table.splitlines()
    assert lines[0] == "| Model      |       rmse |      hr@10 |"
    assert lines[2] == "| popularity |     1.0000 |     0.1000 |"
    assert lines[3] == "| embedding  | **0.9000** | **0.4000** |"


def test_format_table_lines_are_all_the_same_width() -> None:
    """The alignment is the point, so it is asserted rather than eyeballed."""
    comparison = compare_models(
        {
            "popularity": {"rmse": 1.0, "hr@10": 0.1},
            "embedding_mlp": {"rmse": 0.9, "hr@10": 0.4},
        }
    )

    lines = format_table(comparison).splitlines()

    assert len({len(line) for line in lines}) == 1
