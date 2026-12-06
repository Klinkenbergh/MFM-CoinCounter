"""coin_cntr — train and evaluate euro-coin classification models on top of
vision backbones (DINOv3 and, in the future, others).

The package is split into focused submodules:

* :mod:`coin_cntr.backbones`  — backbone registry / factories (``timm`` DINOv3).
* :mod:`coin_cntr.models`     — model registry + concrete models (one file each).
* :mod:`coin_cntr.data`       — datasets + transforms + the crop utility.
* :mod:`coin_cntr.training`   — train / validate / fit loops.
* :mod:`coin_cntr.checkpoint` — save / load checkpoints.
* :mod:`coin_cntr.metadata`   — build the rich ``training_meta`` stored in checkpoints.
* :mod:`coin_cntr.config`     — ``TrainConfig`` + default paths.
* :mod:`coin_cntr.cli`        — the ``coin_cntr <model> <action>`` CLI.
"""

from __future__ import annotations

from coin_cntr.backbones import Backbone, available_backbones, build_backbone
from coin_cntr.checkpoint import (
    apply_checkpoint,
    latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from coin_cntr.cli import main
from coin_cntr.config import (
    DEFAULT_DATASET,
    DEFAULT_DINOV3_WEIGHTS,
    DINOV3_WEIGHTS_BY_BACKBONE,
    TrainConfig,
    default_weights_for_backbone,
    infer_backbone_from_weights,
    trained_dir,
)
from coin_cntr.data import (
    CLASS_NAMES,
    CropSummary,
    DENOM_TO_INDEX,
    DINOV3_PATCH_SIZE,
    AugmentationConfig,
    EuroCoinDetectionDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MultiCoinSegmentationDataset,
    RawMultiCoinSegmentationDataset,
    SegmentationTransform,
    SingleCoinDataset,
    SyntheticConfig,
    UnifiedCoinDataset,
    UnifiedSegmentationDataset,
    UnifiedSingleCoinDataset,
    available_datasets,
    build_dataset,
    build_segmentation_transforms,
    build_transforms,
    crop_dataset,
    get_dataset,
    register_dataset,
)
from coin_cntr.models import (
    CoinClassifier,
    DinoSegmentation,
    ModelSpec,
    available_models,
    build_model,
    get_model,
)
from coin_cntr.training import fit, train_one_epoch, validate

__all__ = [
    "apply_checkpoint",
    "AugmentationConfig",
    "available_backbones",
    "available_datasets",
    "available_models",
    "Backbone",
    "build_backbone",
    "build_dataset",
    "build_model",
    "build_segmentation_transforms",
    "build_transforms",
    "CLASS_NAMES",
    "CoinClassifier",
    "CropSummary",
    "crop_dataset",
    "DEFAULT_DATASET",
    "DEFAULT_DINOV3_WEIGHTS",
    "default_weights_for_backbone",
    "DENOM_TO_INDEX",
    "DinoSegmentation",
    "DINOV3_PATCH_SIZE",
    "DINOV3_WEIGHTS_BY_BACKBONE",
    "EuroCoinDetectionDataset",
    "fit",
    "get_dataset",
    "get_model",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "infer_backbone_from_weights",
    "latest_checkpoint",
    "load_checkpoint",
    "main",
    "ModelSpec",
    "MultiCoinSegmentationDataset",
    "RawMultiCoinSegmentationDataset",
    "register_dataset",
    "save_checkpoint",
    "SegmentationTransform",
    "SingleCoinDataset",
    "SyntheticConfig",
    "TrainConfig",
    "trained_dir",
    "train_one_epoch",
    "UnifiedCoinDataset",
    "UnifiedSegmentationDataset",
    "UnifiedSingleCoinDataset",
    "validate",
]
