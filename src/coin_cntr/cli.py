"""Command-line interface for coin classification.

The CLI is organized as ``coin_cntr <model> <action> [options]``:

* ``<model>`` is one of the registered models (e.g. ``dino-single``),
* ``<action>`` is ``train`` (fit and checkpoint a model) or ``eval``
  (load a checkpoint and report validation metrics).

Trained checkpoints are written to ``models/trained/<model>/epoch-<N>.pt`` by
default, and ``eval`` loads the latest one unless ``--checkpoint`` is given.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from coin_cntr.checkpoint import apply_checkpoint, latest_checkpoint, load_checkpoint
from coin_cntr.config import (
    DEFAULT_DATASET,
    DEFAULT_DINOV3_WEIGHTS,
    TrainConfig,
    default_weights_for_backbone,
    trained_dir,
)
from coin_cntr.data import (
    build_dataset,
    build_segmentation_transforms,
    build_transforms,
    crop_dataset,
    get_dataset,
)
from coin_cntr.models import available_models, build_model, get_model
from coin_cntr.training import fit, validate

_DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _default_dataset_name(model_name: str) -> str:
    """Default dataset kind for a model: the raw dataset matching its task."""
    task = get_model(model_name).task
    return "euro-coin-raw-segmentation" if task == "segmentation" else "single-coin"


def _supports_deterministic_split(dataset_name: str) -> bool:
    """True if the dataset computes a deterministic in-memory image-level split.

    Raw datasets (``single-coin``, ``euro-coin-raw-segmentation``) accept
    ``seed``/``test_split``/``val_split`` and derive the split from image stems.
    Roboflow datasets select an existing ``train``/``valid``/``test`` folder
    instead, so they are handled by :func:`_make_loaders`.
    """
    factory = get_dataset(dataset_name)
    return "seed" in inspect.signature(factory).parameters


def _build_dataset(
    dataset_name: str,
    dataset_root: Path,
    transform,
    limit: int | None,
    split: str | None,
    *,
    seed: int = 0,
    test_split: float = 0.2,
    val_split: float = 0.2,
):
    """Build a registered dataset, passing only the kwargs its factory accepts."""
    factory = get_dataset(dataset_name)
    kwargs = {
        "transform": transform,
        "limit": limit,
        "seed": seed,
        "test_split": test_split,
        "val_split": val_split,
    }
    if split is not None:
        kwargs["split"] = split
    accepted = set(inspect.signature(factory).parameters)
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return factory(dataset_root, **kwargs)


def _make_loaders(dataset: Dataset, batch_size: int, val_split: float, seed: int):
    """Split a dataset into train/val DataLoaders."""
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader


def _make_train_val_loaders(
    dataset_name: str,
    dataset_root: Path,
    transform,
    config: TrainConfig,
    split: str | None,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Build train/val DataLoaders.

    Raw datasets (which compute a deterministic image-level split) are built
    directly as ``split="train"`` and ``split="val"`` so that coins from the same
    source image never cross the train/val boundary. Folder-based datasets are
    built once and split with :func:`_make_loaders`.

    Returns ``(train_loader, val_loader, n_train, n_val)``.
    """
    if _supports_deterministic_split(dataset_name):
        train_ds = _build_dataset(
            dataset_name, dataset_root, transform, config.limit, "train",
            seed=config.seed, test_split=config.test_split, val_split=config.val_split,
        )
        val_ds = _build_dataset(
            dataset_name, dataset_root, transform, config.limit, "val",
            seed=config.seed, test_split=config.test_split, val_split=config.val_split,
        )
        if len(train_ds) + len(val_ds) == 0:
            raise RuntimeError(f"No samples found in {dataset_root}")
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
        return train_loader, val_loader, len(train_ds), len(val_ds)

    dataset = _build_dataset(
        dataset_name, dataset_root, transform, config.limit, split,
        seed=config.seed, test_split=config.test_split, val_split=config.val_split,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found in {dataset_root}")
    train_loader, val_loader = _make_loaders(dataset, config.batch_size, config.val_split, config.seed)
    return train_loader, val_loader, len(train_loader.dataset), len(val_loader.dataset)


def _make_eval_loader(
    dataset_name: str,
    dataset_root: Path,
    transform,
    config: TrainConfig,
    split: str | None,
    test: bool,
) -> tuple[DataLoader, int]:
    """Build a DataLoader for evaluation.

    For raw datasets, ``test`` selects the deterministic ``"test"`` split,
    otherwise the ``"val"`` split. For folder-based datasets, ``--test``
    evaluates the whole selected split; otherwise the dataset is split with
    :func:`_make_loaders` and the validation subset is returned.

    Returns ``(eval_loader, n_eval)``.
    """
    if _supports_deterministic_split(dataset_name):
        split_name = "test" if test else "val"
        eval_ds = _build_dataset(
            dataset_name, dataset_root, transform, config.limit, split_name,
            seed=config.seed, test_split=config.test_split, val_split=config.val_split,
        )
        if len(eval_ds) == 0:
            raise RuntimeError(f"No samples found in {dataset_root}")
        loader = DataLoader(eval_ds, batch_size=config.batch_size, shuffle=False, num_workers=0)
        return loader, len(eval_ds)

    dataset = _build_dataset(
        dataset_name, dataset_root, transform, config.limit, split,
        seed=config.seed, test_split=config.test_split, val_split=config.val_split,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found in {dataset_root}")
    if test:
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
        return loader, len(dataset)
    _, val_loader = _make_loaders(dataset, config.batch_size, config.val_split, config.seed)
    return val_loader, len(val_loader.dataset)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _task_transform(model_name: str, img_size: int):
    """Build the dataset transform matching the model's task."""
    if get_model(model_name).task == "segmentation":
        return build_segmentation_transforms(img_size)
    return build_transforms(img_size)


def _metric_label(model_name: str) -> str:
    """Metric name reported in output: ``'acc'`` or ``'iou'``."""
    return "iou" if get_model(model_name).task == "segmentation" else "acc"


def _default_out_dir(model_name: str, backbone: str | None) -> Path:
    """Default checkpoint directory, namespaced by backbone variant.

    When a backbone variant other than the model's default is selected, its
    checkpoints are written to ``models/trained/<model>-<backbone>`` so they do
    not overwrite the model's default run.
    """
    spec_backbone = get_model(model_name).backbone
    if backbone is not None and backbone != spec_backbone:
        return trained_dir(f"{model_name}-{backbone}")
    return trained_dir(model_name)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=None, help=f"Dataset root (default: {DEFAULT_DATASET}).")
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset kind from the registry (default: single-coin).")
    parser.add_argument("--split", type=str, default=None, help="Split to read for datasets with train/valid/test folders (e.g. test).")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone variant (e.g. dinov3-vits16 / dinov3-vitb16 / dinov3-vitl16). Default: the model's default backbone.")
    parser.add_argument("--img-size", type=int, default=None, help="Input resolution (default: 224).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 16).")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of samples (quick tests).")
    parser.add_argument("--val-split", type=float, default=None, help="Validation fraction (default: 0.2).")
    parser.add_argument("--test-split", type=float, default=None, help="Test fraction held out from the raw dataset (default: 0.2).")
    parser.add_argument("--device", type=str, choices=_DEVICE_CHOICES, default="auto", help="Device (default: auto).")
    parser.add_argument("--out", type=Path, default=None, help=f"Checkpoint/output dir (default: {trained_dir('<model>')}).")


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    _add_common_args(parser)
    parser.add_argument("--weights", type=Path, default=None, help=f"Backbone weights (default: {DEFAULT_DINOV3_WEIGHTS}).")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs (default: 1; for --resume, the checkpoint plan).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1e-3).")
    parser.add_argument("--unfreeze-backbone", action="store_true", help="Also train the backbone (at lr * 0.1).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 0).")
    parser.add_argument("--save-frozen-backbone", action="store_true", help="Include the frozen backbone in checkpoints (otherwise loaded from the weights file).")
    parser.add_argument("--save-best", action="store_true", help="Save only the best-validation-metric checkpoint (best.pt) instead of one per epoch.")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in the output dir.")


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    _add_common_args(parser)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to load (default: latest epoch in the output dir).")
    parser.add_argument("--test", action="store_true", help="Evaluate the whole dataset as a test set (no train/val split).")


def _parse_into_config(args, model_name: str, base: TrainConfig | None = None) -> TrainConfig:
    """Build a TrainConfig from parsed CLI args, defaulting from ``base``."""
    src = base if base is not None else TrainConfig()

    def pick(name: str, default):
        value = getattr(args, name, None)
        return value if value is not None else default

    backbone = pick("backbone", src.backbone)
    weights = pick("weights", src.weights)
    # If a specific backbone variant was requested but no explicit weights were
    # given, use that variant's default pretrained weights.
    if getattr(args, "backbone", None) is not None and getattr(args, "weights", None) is None:
        weights = default_weights_for_backbone(backbone)

    return TrainConfig(
        dataset=pick("dataset", src.dataset),
        weights=weights,
        backbone=backbone,
        img_size=pick("img_size", src.img_size),
        batch_size=pick("batch_size", src.batch_size),
        epochs=pick("epochs", src.epochs),
        lr=pick("lr", src.lr),
        val_split=pick("val_split", src.val_split),
        test_split=pick("test_split", src.test_split),
        limit=pick("limit", src.limit),
        unfreeze_backbone=pick("unfreeze_backbone", src.unfreeze_backbone),
        seed=pick("seed", src.seed),
    )


def _cmd_train(args, model_name: str) -> int:
    # ---- Resolve whether we resume from a saved checkpoint -----------------
    resume_ckpt = None
    if args.resume:
        # The default output dir depends on the requested backbone variant, which
        # we only know after parsing the config. For resume, default to the
        # model's base dir (the config is read from the checkpoint below).
        resume_dir = args.out or _default_out_dir(model_name, args.backbone)
        resume_path = latest_checkpoint(resume_dir)
        if resume_path is None:
            print(f"[train] --resume requested but no checkpoint found in {resume_dir}", file=sys.stderr)
            return 1
        resume_ckpt = load_checkpoint(resume_path, torch.device("cpu"))
        print(f"[train] resuming from {resume_path} (epoch {resume_ckpt['epoch']})")

    base_config = TrainConfig.from_dict(resume_ckpt["config"]) if resume_ckpt else None
    config = _parse_into_config(args, model_name, base=base_config)

    out_dir = args.out or _default_out_dir(model_name, config.backbone)

    device = _resolve_device(args.device)
    _set_seed(config.seed)
    print(f"[device] {device}")

    if resume_ckpt is not None:
        model = build_model(resume_ckpt["model_name"], config, device)
        apply_checkpoint(model, resume_ckpt)
        start_epoch = resume_ckpt["epoch"] + 1
    else:
        model = build_model(model_name, config, device)
        start_epoch = 1

    dataset_name = args.dataset_name or _default_dataset_name(model_name)
    train_loader, val_loader, n_train, n_val = _make_train_val_loaders(
        dataset_name,
        config.dataset,
        _task_transform(model_name, config.img_size),
        config,
        args.split,
    )
    print(f"[data] {n_train + n_val} samples from {config.dataset} ({dataset_name})")
    print(f"[data] train: {n_train} | val: {n_val}")

    if config.epochs < start_epoch:
        print(f"[train] already trained through epoch {config.epochs}; nothing to do.")
        return 0

    history = fit(
        model,
        train_loader,
        val_loader,
        config,
        model_name,
        device,
        out_dir,
        start_epoch=start_epoch,
        save_frozen_backbone=args.save_frozen_backbone,
        save_best=args.save_best,
    )
    metric_key = _metric_label(model_name)
    metric_vals = history.get(f"val_{metric_key}", [])
    if metric_vals:
        best_epoch = int(np.argmax(metric_vals)) + start_epoch
        print(f"[train] best val {metric_key} {max(metric_vals):.3f} at epoch {best_epoch}")
    print(f"[train] checkpoints written to {out_dir}")
    return 0


def _cmd_eval(args, model_name: str) -> int:
    out_dir = args.out or _default_out_dir(model_name, args.backbone)
    if args.checkpoint is not None:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = latest_checkpoint(out_dir)
        if ckpt_path is None:
            print(f"[eval] no checkpoint found in {out_dir}", file=sys.stderr)
            return 1

    device = _resolve_device(args.device)
    ckpt = load_checkpoint(ckpt_path, device)
    print(f"[eval] loaded {ckpt_path} (epoch {ckpt['epoch']}, model '{ckpt['model_name']}')")

    base_config = TrainConfig.from_dict(ckpt["config"])
    config = _parse_into_config(args, model_name, base=base_config)
    _set_seed(config.seed)

    model = build_model(ckpt["model_name"], config, device)
    apply_checkpoint(model, ckpt)
    model.eval()

    dataset_name = args.dataset_name or _default_dataset_name(model_name)
    eval_loader, n_eval = _make_eval_loader(
        dataset_name,
        config.dataset,
        _task_transform(model_name, config.img_size),
        config,
        args.split,
        args.test,
    )

    metric_key = _metric_label(model_name)
    criterion = torch.nn.CrossEntropyLoss()
    label = "test" if args.test else "val"
    eval_loss, eval_metric = validate(model, eval_loader, criterion, device)
    if metric_key == "acc":
        print(f"[eval] {label} loss {eval_loss:.4f} | {label} acc {eval_metric:.3f} "
              f"({int(eval_metric * n_eval)}/{n_eval})")
    else:
        print(f"[eval] {label} loss {eval_loss:.4f} | {label} {metric_key} {eval_metric:.3f}")
    return 0


def _cmd_crop(args, model_name: str | None = None) -> int:
    """Cut a multi-coin YOLO dataset into single-coin crops."""
    dataset_dir = Path(args.dataset).resolve()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = dataset_dir / out_dir
    summary = crop_dataset(
        dataset_dir,
        out_dir,
        pad=args.pad,
        min_size=args.min_size,
        overwrite=args.overwrite,
    )
    print(f"[crop] {dataset_dir} -> {out_dir.resolve()}")
    print(summary)
    return 0


def _add_crop_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Multi-coin dataset directory (containing 'images'/'labels'). Default: {DEFAULT_DATASET}.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default="single_coin",
        help="Output subdirectory (created inside the dataset dir, or an absolute path). Default: single_coin.",
    )
    parser.add_argument(
        "--pad",
        type=float,
        default=0.0,
        help="Padding around each bounding box as a fraction of the box size (e.g. 0.05). Default: 0.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=1,
        help="Skip crops whose width or height is below this many pixels. Default: 1.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output crops instead of skipping them.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coin_cntr",
        description="Train and evaluate coin-classification models on top of vision backbones.",
    )
    sub = parser.add_subparsers(dest="model", required=True, metavar="<model>")

    for name in available_models():
        spec = get_model(name)
        model_parser = sub.add_parser(name, help=spec.description)
        action = model_parser.add_subparsers(dest="action", required=True, metavar="<action>")

        train_parser = action.add_parser("train", help="Train the model and save per-epoch checkpoints.")
        _add_train_args(train_parser)
        train_parser.set_defaults(func=_cmd_train, model_name=name)

        eval_parser = action.add_parser("eval", help="Load a checkpoint and report validation metrics.")
        _add_eval_args(eval_parser)
        eval_parser.set_defaults(func=_cmd_eval, model_name=name)

    crop_parser = sub.add_parser(
        "crop", help="Cut a multi-coin YOLO dataset into single-coin crops."
    )
    _add_crop_args(crop_parser)
    crop_parser.set_defaults(func=_cmd_crop, model_name=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args, getattr(args, "model_name", None))


if __name__ == "__main__":
    raise SystemExit(main())
