"""Training and evaluation loops for coin-classification models."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from coin_cntr.checkpoint import save_checkpoint
from coin_cntr.config import TrainConfig
from coin_cntr.models import CoinClassifier


def train_one_epoch(
    model: CoinClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch; returns ``(mean_loss, accuracy)``."""
    if model.backbone_frozen:
        model.backbone.eval()
    else:
        model.backbone.train()
    model.head.train()

    total_loss, correct, n = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        n += images.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def validate(
    model: CoinClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate on ``loader``; returns ``(mean_loss, accuracy)``."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        n += images.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def fit(
    model: CoinClassifier,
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
) -> dict[str, list[float]]:
    """Run the training loop, recording and checkpointing every epoch.

    ``start_epoch`` lets a resumed run continue where it left off (the loop goes
    from ``start_epoch`` to ``config.epochs`` inclusive). Returns a ``history``
    dict of per-epoch metrics.

    Checkpointing
    -------------
    * A checkpoint is written to ``out_dir / f"epoch-{epoch}.pt"`` after each
      epoch, unless ``save_best`` is set (then only ``out_dir / "best.pt"`` is
      written, keeping the best-validation-accuracy epoch).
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

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    # A trainable (unfrozen) backbone must always be saved; a frozen one is only
    # saved if explicitly requested.
    include_backbone = config.unfreeze_backbone or save_frozen_backbone
    best_val_acc = float("-inf")

    for epoch in range(start_epoch, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        log(
            f"epoch {epoch}/{config.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f}"
        )

        metrics = {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        if save_best:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(
                    out_dir / "best.pt",
                    model=model,
                    config=config,
                    model_name=model_name,
                    epoch=epoch,
                    metrics=metrics,
                    include_backbone=include_backbone,
                    history=history,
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
            )

    # ``best.pt`` is written at the best-accuracy epoch, so its stored history is
    # only partial. Patch it with the full run history so the learning curves can
    # be drawn on load even when the best epoch was not the last one.
    if save_best:
        best_path = out_dir / "best.pt"
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location="cpu")
            best_ckpt["history"] = history
            torch.save(best_ckpt, best_path)

    return history
