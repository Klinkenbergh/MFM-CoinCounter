"""Dataset and preprocessing for coin models.

The submodule is organized by dataset kind. Each dataset lives in its own file
and is registered by name, so new datasets can be added without touching the
rest of the codebase:

* :mod:`coin_cntr.data.transforms` — ImageNet mean/std + resize/normalize transform.
* :mod:`coin_cntr.data.crop`       — cut a multi-coin YOLO dataset into single-coin crops.
* :mod:`coin_cntr.data.single_coin` — :class:`SingleCoinDataset` (the current dataset).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from torch.utils.data import Dataset

from coin_cntr.data.crop import (
    CropSummary,
    bbox_to_pixels,
    clamp,
    crop_dataset,
    parse_label_line,
)
from coin_cntr.data.single_coin import SingleCoinDataset
from coin_cntr.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transforms

#: name -> factory(root, **kwargs) -> Dataset
_DATASETS: dict[str, Callable[..., Dataset]] = {}


def register_dataset(name: str) -> Callable[[Callable[..., Dataset]], Callable[..., Dataset]]:
    """Register a dataset factory under ``name`` (usable as a decorator)."""

    def decorator(factory: Callable[..., Dataset]) -> Callable[..., Dataset]:
        if name in _DATASETS:
            raise ValueError(f"Dataset '{name}' is already registered")
        _DATASETS[name] = factory
        return factory

    return decorator


def build_dataset(name: str, root: Path, **kwargs) -> Dataset:
    """Build a registered dataset by name."""
    if name not in _DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(_DATASETS)}")
    return _DATASETS[name](root, **kwargs)


def available_datasets() -> list[str]:
    return sorted(_DATASETS)


# Register the built-in datasets.
register_dataset("single-coin")(SingleCoinDataset)

__all__ = [
    "bbox_to_pixels",
    "build_dataset",
    "build_transforms",
    "clamp",
    "CropSummary",
    "crop_dataset",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "available_datasets",
    "parse_label_line",
    "register_dataset",
    "SingleCoinDataset",
]
