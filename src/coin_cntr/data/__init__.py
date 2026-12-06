"""Dataset and preprocessing for coin models.

The submodule is organized by dataset kind. Each dataset lives in its own file
and is registered by name, so new datasets can be added without touching the
rest of the codebase:

* :mod:`coin_cntr.data.annotations` — canonical classes + unified in-memory records.
* :mod:`coin_cntr.data.reader`       — read any on-disk format into :class:`ImageRecord`.
* :mod:`coin_cntr.data.unified`      — :class:`UnifiedCoinDataset` (single code path).
* :mod:`coin_cntr.data.augment`      — rotation / color / context-crop augmentation.
* :mod:`coin_cntr.data.synthetic`    — on-the-fly synthetic coin-into-table images.
* :mod:`coin_cntr.data.transforms`   — ImageNet mean/std + resize/normalize transform.
* :mod:`coin_cntr.data.crop`         — cut a multi-coin YOLO dataset into single-coin crops.
* :mod:`coin_cntr.data.split`        — deterministic image-level train/val/test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from torch.utils.data import Dataset

from coin_cntr.data.annotations import (
    CLASS_NAMES,
    DENOM_TO_INDEX,
    CoinAnnotation,
    DatasetInfo,
    ImageRecord,
    load_dataset_info,
)
from coin_cntr.data.augment import AugmentationConfig
from coin_cntr.data.crop import (
    CropSummary,
    bbox_to_pixels,
    clamp,
    crop_dataset,
    parse_label_line,
)
from coin_cntr.data.euro_coin_detection import (
    EuroCoinDetectionDataset,
    corners_to_aabb,
    parse_obb_line,
)
from coin_cntr.data.multi_coin import MultiCoinSegmentationDataset
from coin_cntr.data.raw_multi_coin import RawMultiCoinSegmentationDataset
from coin_cntr.data.reader import read_image_records
from coin_cntr.data.single_coin import SingleCoinDataset
from coin_cntr.data.split import SPLITS, image_stems, partition_stems, split_image_stems
from coin_cntr.data.synthetic import SyntheticConfig
from coin_cntr.data.transforms import (
    DINOV3_PATCH_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SegmentationTransform,
    build_segmentation_transforms,
    build_transforms,
    make_dynamic_collate,
    resize_pad_to_tensor,
    sample_dynamic_size,
)
from coin_cntr.data.unified import (
    UnifiedCoinDataset,
    UnifiedSegmentationDataset,
    UnifiedSingleCoinDataset,
)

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


def get_dataset(name: str) -> Callable[..., Dataset]:
    """Return the registered dataset factory for ``name``."""
    if name not in _DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(_DATASETS)}")
    return _DATASETS[name]


def available_datasets() -> list[str]:
    return sorted(_DATASETS)


# Register the built-in datasets.
register_dataset("single-coin")(SingleCoinDataset)
register_dataset("euro-coin-detection")(EuroCoinDetectionDataset)
register_dataset("euro-coin-segmentation")(MultiCoinSegmentationDataset)
register_dataset("euro-coin-raw-segmentation")(RawMultiCoinSegmentationDataset)
register_dataset("unified-single")(UnifiedSingleCoinDataset)
register_dataset("unified-segmentation")(UnifiedSegmentationDataset)

__all__ = [
    "AugmentationConfig",
    "bbox_to_pixels",
    "build_dataset",
    "build_segmentation_transforms",
    "build_transforms",
    "clamp",
    "CLASS_NAMES",
    "CoinAnnotation",
    "corners_to_aabb",
    "CropSummary",
    "crop_dataset",
    "DENOM_TO_INDEX",
    "DINOV3_PATCH_SIZE",
    "DatasetInfo",
    "EuroCoinDetectionDataset",
    "ImageRecord",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "load_dataset_info",
    "make_dynamic_collate",
    "MultiCoinSegmentationDataset",
    "parse_label_line",
    "parse_obb_line",
    "RawMultiCoinSegmentationDataset",
    "read_image_records",
    "resize_pad_to_tensor",
    "sample_dynamic_size",
    "SegmentationTransform",
    "SingleCoinDataset",
    "SPLITS",
    "SyntheticConfig",
    "UnifiedCoinDataset",
    "UnifiedSegmentationDataset",
    "UnifiedSingleCoinDataset",
    "available_datasets",
    "get_dataset",
    "image_stems",
    "partition_stems",
    "register_dataset",
    "split_image_stems",
]
