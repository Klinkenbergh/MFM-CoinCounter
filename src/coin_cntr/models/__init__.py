"""Model registry and concrete models.

Importing this package registers every built-in model (each model lives in its
own file and calls :func:`register_model`). The CLI generates one subcommand
per registered model.
"""

from __future__ import annotations

from coin_cntr.models.base import (
    CoinClassifier,
    ModelSpec,
    available_models,
    build_model,
    get_model,
    register_model,
)
from coin_cntr.models.segmentation import DinoSegmentation
from coin_cntr.models import segmentation  # noqa: F401  (registers the model)
from coin_cntr.models import single_coin  # noqa: F401  (registers the model)

__all__ = [
    "available_models",
    "build_model",
    "CoinClassifier",
    "DinoSegmentation",
    "get_model",
    "ModelSpec",
    "register_model",
]
