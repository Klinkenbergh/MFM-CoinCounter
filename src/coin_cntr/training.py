"""Training and evaluation loops for coin models.

Two tasks are supported, selected by ``model.task``:

* ``"classification"`` — the model outputs ``[B, C]`` logits; the metric is
  accuracy.
* ``"segmentation"`` — the model outputs ``[B, C, H, W]`` per-patch logits; the
  metric is mean IoU over the ``C`` classes.

Both use a :class:`torch.nn.CrossEntropyLoss` (which handles ``[B, C, H, W]``
logits vs. ``[B, H, W]`` integer targets for segmentation).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from coin_cntr.checkpoint import save_checkpoint
from coin_cntr.config import TrainConfig
from coin_cntr.metadata import build_training_metadata, default_dataset_kind
from coin_cntr.models import CoinClassifier


def _metric_key(model: nn.Module) -> str:
    """Name of the metric recorded in history: ``"acc"`` or ``"iou"``."""
    return "iou" if getattr(model, "task", "classification") == "segmentation" else "acc"


def _compute_metric(model: nn.Module, logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Return a scalar metric in ``[0, 1]`` for the model's task."""
    if getattr(model, "task", "classification") == "segmentation":
        num_classes = logits.shape[1]
        return _mean_iou(logits, targets, num_classes)
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def _mean_iou(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """Mean IoU over all classes.

    Classes absent from the batch (no prediction and no target pixel) count as
    perfectly predicted (IoU 1), which keeps the metric stable across batches.
    """
    preds = logits.argmax(dim=1)
    ious = []
    for c in range(num_classes):
        pred_c = preds == c
        tgt_c = targets == c
        inter = (pred_c & tgt_c).sum().item()
        union = (pred_c | tgt_c).sum().item()
        ious.append(1.0 if union == 0 else inter / union)
    return sum(ious) / len(ious)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch; returns ``(mean_loss, metric)``."""
    if model.backbone_frozen:
        model.backbone.eval()
    else:
        model.backbone.train()
    model.head.train()

    total_loss, metric, n = 0.0, 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        metric += _compute_metric(model, logits, targets) * images.size(0)
        n += images.size(0)
    return total_loss / max(n, 1), metric / max(n, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate on ``loader``; returns ``(mean_loss, metric)``."""
    model.eval()
    total_loss, metric, n = 0.0, 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        metric += _compute_metric(model, logits, targets) * images.size(0)
        n += images.size(0)
    return total_loss / max(n, 1), metric / max(n, 1)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    model_name: str,
    device: torch.device,
    out_dir: Path,
    start_epoch: int = 1,
    save_frozen_backbone: bool = False,
    save_best: bool = False,
    log: Callable[[str], None] = print,
    dataset_kind: str | None = None,
) -> dict[str, list[float]]:
    """Run the training loop, recording and checkpointing every epoch.

    ``start_epoch`` lets a resumed run continue where it left off (the loop goes
    from ``start_epoch`` to ``config.epochs`` inclusive). Returns a ``history``
    dict of per-epoch metrics.

    The history keys depend on the task: ``train_loss``/``val_loss`` plus
    ``train_acc``/``val_acc`` for classification or ``train_iou``/``val_iou`` for
    segmentation.

    ``dataset_kind`` is the registered dataset kind used to build the loaders
    (e.g. ``"unified-single"``). It is recorded in the checkpoint's
    ``training_meta``; when ``None`` it is inferred from the model's task.

    Checkpointing
    -------------
    * A checkpoint is written to ``out_dir / f"epoch-{epoch}.pt"`` after each
      epoch, unless ``save_best`` is set (then only ``out_dir / "best.pt"`` is
      written, keeping the best-validation-metric epoch).
    * A frozen backbone is **excluded** from checkpoints by default (it is
      re-loaded from ``config.weights`` on load) unless ``save_frozen_backbone``
      is set. A fine-tuned (unfrozen) backbone is always included.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=config.lr)
    if config.unfreeze_backbone:
        optimizer.add_param_group(
            {"params": model.backbone.parameters(), "lr": config.lr * 0.1}
        )

    # Build the rich training metadata once (it is constant across epochs) so it
    # is stored in every checkpoint and can be read by the ONNX export pipeline.
    training_meta = build_training_metadata(
        model_name=model_name,
        model=model,
        config=config,
        dataset_kind=dataset_kind or default_dataset_kind(model_name),
        train_ds=train_loader.dataset,
        val_ds=val_loader.dataset,
        device=device,
        optimizer=optimizer,
    )

    metric_key = _metric_key(model)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        f"train_{metric_key}": [],
        f"val_{metric_key}": [],
    }

    # A trainable (unfrozen) backbone must always be saved; a frozen one is only
    # saved if explicitly requested.
    include_backbone = config.unfreeze_backbone or save_frozen_backbone
    best_val_metric = float("-inf")

    for epoch in range(start_epoch, config.epochs + 1):
        train_loss, train_metric = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metric = validate(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history[f"train_{metric_key}"].append(train_metric)
        history[f"val_{metric_key}"].append(val_metric)

        log(
            f"epoch {epoch}/{config.epochs} | "
            f"train loss {train_loss:.4f} {metric_key} {train_metric:.3f} | "
            f"val loss {val_loss:.4f} {metric_key} {val_metric:.3f}"
        )

        metrics = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            f"train_{metric_key}": train_metric,
            f"val_{metric_key}": val_metric,
        }
        if save_best:
            if val_metric > best_val_metric:
                best_val_metric = val_metric
                save_checkpoint(
                    out_dir / "best.pt",
                    model=model,
                    config=config,
                    model_name=model_name,
                    epoch=epoch,
                    metrics=metrics,
                    include_backbone=include_backbone,
                    history=history,
                    training_meta=training_meta,
                )
        else:
            save_checkpoint(
                out_dir / f"epoch-{epoch}.pt",
                model=model,
                config=config,
                model_name=model_name,
                epoch=epoch,
                metrics=metrics,
                include_backbone=include_backbone,
                history=history,
                training_meta=training_meta,
            )

    # ``best.pt`` is written at the best-metric epoch, so its stored history is
    # only partial. Patch it with the full run history so the learning curves can
    # be drawn on load even when the best epoch was not the last one.
    if save_best:
        best_path = out_dir / "best.pt"
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location="cpu")
            best_ckpt["history"] = history
            torch.save(best_ckpt, best_path)

    return history
