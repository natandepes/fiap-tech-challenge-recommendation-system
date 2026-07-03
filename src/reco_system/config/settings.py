"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the reco_system package.

    All fields are read from environment variables prefixed with `RECO_`
    (e.g. `RECO_RANDOM_SEED`) or from a `.env` file in the working directory.
    Unprefixed environment variables are ignored.

    Attributes:
        models_dir: Directory where trained model artifacts are stored.
        data_dir: Directory containing raw and processed datasets.
        random_seed: Seed used to make torch/numpy/sklearn runs reproducible.
        log_level: Logging level for the `reco_system` package (e.g. "INFO").
        mlflow_tracking_uri: MLflow tracking server URI (file store by default,
            overridden to the compose service URL when running in Docker).
    """

    model_config = SettingsConfigDict(env_prefix="RECO_", env_file=".env")

    models_dir: Path = Path("models")
    data_dir: Path = Path("data")
    random_seed: int = 42
    log_level: str = "INFO"
    mlflow_tracking_uri: str = "file:./mlruns"
