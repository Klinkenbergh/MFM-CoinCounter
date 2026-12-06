"""Save / load model checkpoints and locate the latest one.

Checkpoints live in ``<out_dir>/epoch-<N>.pt`` (or ``best.pt``) and contain
everything needed to rebuild the model: the model name, the full training
config, the epoch, the metrics and the model weights.

To keep frozen linear-probing runs small, the (frozen) backbone is **excluded**
from the checkpoint by default and re-loaded from the separate weights file
(``config.weights``) on load. Pass ``include_backbone=True`` to save the full
backbone + head state dict anyway (e.g. for fine-tuned or ``--save-frozen-backbone``
runs).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from coin_cntr.config import TrainConfig


def save_checkpoint(
    path: Path,
    model: nn.Module,
    config: TrainConfig,
    model_name: str,
    epoch: int,
    metrics: dict[str, float],
    include_backbone: bool,
    history: dict[str, list[float]] | None = None,
    training_meta: dict | None = None,
) -> None:
    """Serialize a model checkpoint to ``path``.

    When ``include_backbone`` is false, only the head weights are stored (the
    backbone is rebuilt from ``config.weights`` on load). Otherwise the full
    ``backbone.*`` + ``head.*`` state dict is stored.

    ``history`` holds the per-epoch training/validation metrics (``train_loss``,
    ``train_acc``, ``val_loss``, ``val_acc``) so the learning curves can be drawn
    later when a checkpoint is loaded without re-training.

    ``training_meta`` is the rich training-metadata dict built at train time
    (see :func:`coin_cntr.metadata.build_training_metadata`). It stores every
    training parameter plus the run-time facts (real/synthetic counts, dataset
    kind and roots, resolved backbone, task/classes, optimizer/criterion) that
    the ONNX export pipeline reads to populate the app's model registry.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_name": model_name,
        "config": config.to_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "backbone_included": include_backbone,
        "history": history or {},
    }
    if training_meta is not None:
        checkpoint["training_meta"] = training_meta
    if include_backbone:
        checkpoint["state_dict"] = model.state_dict()
    else:
        checkpoint["head_state_dict"] = model.head.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a checkpoint dict (without rebuilding the model)."""
    return torch.load(path, map_location=device)


def apply_checkpoint(model: nn.Module, checkpoint: dict) -> nn.Module:
    """Load the weights from a checkpoint into an already-built ``model``.

    For head-only checkpoints (``backbone_included`` is false) only the head is
    loaded; the backbone must already be built (and loaded) by the caller.
    Returns ``model`` for chaining.
    """
    if checkpoint.get("backbone_included", True):
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.head.load_state_dict(checkpoint["head_state_dict"])
    return model


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Return the checkpoint to load by default.

    Prefers ``best.pt`` (written by ``--save-best``) if present, otherwise the
    highest-numbered ``epoch-<N>.pt``.
    """
    if not out_dir.is_dir():
        return None
    best = out_dir / "best.pt"
    if best.exists():
        return best
    files = list(out_dir.glob("epoch-*.pt"))
    if not files:
        return None
    return max(files, key=_epoch_number)


def _epoch_number(path: Path) -> int:
    try:
        return int(path.stem.split("-")[-1])
    except ValueError:
        return -1
