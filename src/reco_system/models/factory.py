"""Factory for creating recommendation models by name."""

from reco_system.features.pipeline import FittedEncoders
from reco_system.models.base import RecommenderModel
from reco_system.models.baselines import NMFModel, PopularityModel, RandomModel
from reco_system.models.embedding import EmbeddingMFModel


class ModelFactory:
    """Creates RecommenderModel instances from a string name.

    New model types are added via `register()` instead of editing this
    class, so later stages extend the factory without modifying its
    existing code — `svd_nmf`/`embedding` themselves are registered below
    via explicit import + dict entry (not `register()`), so that
    `ModelFactory.create(...)` works from the mere `from
    reco_system.models.factory import ModelFactory` import that
    `train_stage.py` uses, without requiring a side-effecting import of
    the concrete model modules.
    """

    _registry: dict[str, type[RecommenderModel]] = {
        "popularity": PopularityModel,
        "random": RandomModel,
        "svd_nmf": NMFModel,
        "embedding": EmbeddingMFModel,
    }

    @classmethod
    def create(cls, name: str, **kwargs: object) -> RecommenderModel:
        """Instantiate a registered model by name.

        Args:
            name: Registered model name (e.g. "popularity", "random").
            **kwargs: Forwarded to the model's constructor.

        Returns:
            A new, unfitted RecommenderModel instance.

        Raises:
            ValueError: If `name` is not registered.
        """
        if name not in cls._registry:
            known = ", ".join(sorted(cls._registry))
            raise ValueError(f"Unknown model '{name}'. Known models: {known}")
        return cls._registry[name](**kwargs)

    @classmethod
    def register(cls, name: str, model_cls: type[RecommenderModel]) -> None:
        """Register a new model type under a name.

        Args:
            name: Name to register the model under.
            model_cls: A RecommenderModel subclass (not an instance).
        """
        cls._registry[name] = model_cls


def build_model_kwargs(model_name: str, config: dict, encoders: FittedEncoders) -> dict:
    """Maps `model_name` to the kwargs its constructor expects.

    Args:
        model_name: One of "popularity", "random", "svd_nmf", "embedding".
        config: Parsed `configs/train.yaml` (all fields for all models).
        encoders: Fitted encoders, for embedding-table sizing via
            `known_indices()`.

    Returns:
        Dict of kwargs ready to pass as `ModelFactory.create(model_name,
        **kwargs)`.

    Raises:
        ValueError: If `model_name` is not one of the 4 known names.
    """
    if model_name == "popularity":
        return {}
    if model_name == "random":
        return {"seed": config["seed"]}
    if model_name == "svd_nmf":
        return {"n_components": config["n_components"], "seed": config["seed"]}
    if model_name == "embedding":
        return {
            "num_users": len(encoders.user_encoder.known_indices()),
            "num_items": len(encoders.item_encoder.known_indices()),
            "embedding_dim": config["embedding_dim"],
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "learning_rate": config["learning_rate"],
            "patience": config["patience"],
            "seed": config["seed"],
        }
    raise ValueError(f"Unknown model_name '{model_name}'")
