"""Factory for creating recommendation models by name."""

from reco_system.models.base import RecommenderModel
from reco_system.models.baselines import PopularityModel, RandomModel


class ModelFactory:
    """Creates RecommenderModel instances from a string name.

    New model types are added via `register()` instead of editing this
    class, so later stages (e.g. an embedding-based PyTorch model in Etapa 4)
    extend the factory without modifying its existing code.
    """

    _registry: dict[str, type[RecommenderModel]] = {
        "popularity": PopularityModel,
        "random": RandomModel,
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
