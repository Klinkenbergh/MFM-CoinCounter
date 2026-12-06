"""Build the rich training metadata stored inside checkpoints.

Every training run records a ``training_meta`` dict in its checkpoint. It holds
the **full** set of training parameters *and* the run-time facts that are not
known from the config alone: the resolved backbone, the real / synthetic
example counts, the dataset kind and roots, the task and class names, and the
optimizer / criterion.

The ONNX export pipeline (:mod:`scripts.build_app_models`) reads this metadata
to populate the app's ``models/models.json`` registry, so the app build never
has to re-derive these values from the config by rebuilding the dataset.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import Dataset

from coin_cntr.config import TrainConfig, infer_backbone_from_weights
from coin_cntr.data.annotations import CLASS_NAMES
from coin_cntr.models import get_model


def default_dataset_kind(model_name: str) -> str:
    """The unified dataset kind a model uses by default (classification/seg)."""
    task = get_model(model_name).task
    return "unified-segmentation" if task == "segmentation" else "unified-single"


def dataset_counts(ds: Dataset) -> tuple[int, int]:
    """Return ``(n_real, n_synthetic_per_epoch)`` for a dataset.

    The unified datasets expose ``_n_real`` / ``_synthetic_count`` (the real
    sample count and how many synthetic samples are appended each epoch). Other
    datasets fall back to ``len(ds)`` with no synthetic samples.
    """
    n_real = getattr(ds, "_n_real", None)
    if n_real is None:
        n_real = len(ds)
    n_synth = getattr(ds, "_synthetic_count", 0) or 0
    return int(n_real), int(n_synth)


def _optimizer_meta(optimizer: torch.optim.Optimizer | None, config: TrainConfig) -> dict:
    """Describe the optimizer (its actual param groups when available)."""
    if optimizer is not None:
        groups = optimizer.param_groups
        return {
            "name": optimizer.__class__.__name__.lower(),
            "lr": groups[0].get("lr", config.lr),
            "weight_decay": groups[0].get("weight_decay", 0.0),
            "backbone_lr": groups[1].get("lr") if len(groups) > 1 else None,
        }
    # Fallback: describe the optimizer the training loop builds from the config
    # (``torch.optim.AdamW`` with a default weight decay of 0.01).
    return {
        "name": "adamw",
        "lr": config.lr,
        "weight_decay": 0.01,
        "backbone_lr": config.lr * 0.1 if config.unfreeze_backbone else None,
    }


def build_training_metadata(
    *,
    model_name: str,
    model: nn.Module,
    config: TrainConfig,
    dataset_kind: str,
    train_ds: Dataset,
    val_ds: Dataset,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """Return the comprehensive ``training_meta`` dict for a checkpoint.

    It captures every training parameter, including the ones that are only known
    at run time (the resolved backbone, the real / synthetic example counts, the
    dataset kind and roots, the task + class names, the optimizer and criterion).
    """
    spec = get_model(model_name)
    n_real, n_synth = dataset_counts(train_ds)
    n_val = len(val_ds)

    backbone = config.backbone or infer_backbone_from_weights(config.weights) or spec.backbone
    roots = config.dataset if isinstance(config.dataset, (list, tuple)) else [config.dataset]
    roots = [str(p) for p in roots]
    backbone_frozen = bool(getattr(model, "backbone_frozen", not config.unfreeze_backbone))

    return {
        "model": {
            "name": model_name,
            "task": spec.task,
            "num_classes": spec.num_classes,
            "class_names": list(CLASS_NAMES),
            "backbone": backbone,
            "backbone_frozen": backbone_frozen,
        },
        "dataset": {
            "kind": dataset_kind,
            "roots": roots,
            "n_train_real": n_real,
            "n_val": n_val,
            "n_synthetic_per_epoch": n_synth,
            "synthetic_enabled": config.synthetic is not None,
            "synthetic_ratio": config.synthetic_ratio,
            "synthetic_prob": config.synthetic_prob,
        },
        "optimizer": _optimizer_meta(optimizer, config),
        "criterion": "cross_entropy",
        "device": str(device),
        # The full config (already stored at checkpoint["config"], but included
        # here so ``training_meta`` is a self-contained record of the run).
        "config": config.to_dict(),
    }
