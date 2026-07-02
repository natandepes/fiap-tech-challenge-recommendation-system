"""Tests for the Pydantic Settings configuration."""

from pathlib import Path

from reco_system.config import Settings


def test_settings_loads_default_values_when_no_env_vars_set(monkeypatch) -> None:
    monkeypatch.delenv("RECO_MODELS_DIR", raising=False)
    monkeypatch.delenv("RECO_DATA_DIR", raising=False)
    monkeypatch.delenv("RECO_RANDOM_SEED", raising=False)
    monkeypatch.delenv("RECO_LOG_LEVEL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.models_dir == Path("models")
    assert settings.data_dir == Path("data")
    assert settings.random_seed == 42
    assert settings.log_level == "INFO"


def test_settings_reads_prefixed_env_var(monkeypatch) -> None:
    monkeypatch.setenv("RECO_RANDOM_SEED", "7")

    settings = Settings(_env_file=None)

    assert settings.random_seed == 7


def test_settings_ignores_unprefixed_env_var(monkeypatch) -> None:
    monkeypatch.delenv("RECO_RANDOM_SEED", raising=False)
    monkeypatch.setenv("RANDOM_SEED", "999")

    settings = Settings(_env_file=None)

    assert settings.random_seed == 42
