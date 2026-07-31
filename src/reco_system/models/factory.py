"""Factory for creating recommendation models by name."""

from reco_system.features.pipeline import FittedEncoders
from reco_system.models.base import RecommenderModel
from reco_system.models.baselines import NMFModel, PopularityModel, RandomModel
from reco_system.models.embedding import EmbeddingMFModel, EmbeddingMLPModel

#: Model names backed by a PyTorch net trained via `EmbeddingTrainingLoop`.
#: These are the models that get a validation fold for early stopping and
#: the `mlflow.pytorch` logging treatment in `train_stage.py`; the
#: scikit-learn baselines get neither.
NEURAL_MODEL_NAMES = ("embedding", "embedding_mlp")

#: Model names logged to MLflow with a serving flavor, so their metrics can
#: be reproduced from the run alone. `random` is the one model left out: it
#: draws from an RNG that advances on every call, so a served copy cannot
#: reproduce its own numbers — and it does not need to, since its HR@10 is
#: analytically ~1/(1 + n_negatives) * k. It exists to show the metrics
#: discriminate, not as a candidate worth preserving as an artifact.
SERVABLE_MODEL_NAMES = ("popularity", "svd_nmf", *NEURAL_MODEL_NAMES)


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
        "embedding_mlp": EmbeddingMLPModel,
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


def _build_neural_kwargs(config: dict, encoders: FittedEncoders) -> dict:
    """Builds the kwargs shared by every `NEURAL_MODEL_NAMES` architecture.

    Args:
        config: Parsed `configs/train.yaml`.
        encoders: Fitted encoders, for embedding-table sizing via
            `known_indices()`.

    Returns:
        Dict of constructor kwargs common to the embedding architectures.
    """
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


def build_model_kwargs(model_name: str, config: dict, encoders: FittedEncoders) -> dict:
    """Maps `model_name` to the kwargs its constructor expects.

    Args:
        model_name: One of the 5 registered model names.
        config: Parsed `configs/train.yaml` (all fields for all models).
        encoders: Fitted encoders, for embedding-table sizing via
            `known_indices()`.

    Returns:
        Dict of kwargs ready to pass as `ModelFactory.create(model_name,
        **kwargs)`.

    Raises:
        ValueError: If `model_name` is not one of the 5 known names.
    """
    if model_name == "popularity":
        return {"damping": config["damping"]}
    if model_name == "random":
        return {"seed": config["seed"]}
    if model_name == "svd_nmf":
        return {"n_components": config["n_components"], "seed": config["seed"]}
    if model_name == "embedding":
        return _build_neural_kwargs(config, encoders)
    if model_name == "embedding_mlp":
        return {
            **_build_neural_kwargs(config, encoders),
            "hidden_dim": config["hidden_dim"],
        }
    raise ValueError(f"Unknown model_name '{model_name}'")
