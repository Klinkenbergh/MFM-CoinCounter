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
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from coin_cntr.checkpoint import apply_checkpoint, latest_checkpoint, load_checkpoint
from coin_cntr.config import (
    DEFAULT_DATASET,
    DEFAULT_DINOV3_WEIGHTS,
    TrainConfig,
    default_weights_for_backbone,
    trained_dir,
)
from coin_cntr.data import (
    DINOV3_PATCH_SIZE,
    AugmentationConfig,
    SyntheticConfig,
    build_dataset,
    build_segmentation_transforms,
    build_transforms,
    crop_dataset,
    get_dataset,
    make_dynamic_collate,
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


def _dataset_kind(model_name: str, dataset_name: str | None) -> str:
    """Pick the registered dataset kind to build.

    When ``dataset_name`` is given explicitly, honor it (the legacy per-format
    datasets still work). Otherwise use the unified dataset matching the model's
    task, so augmentation / synthetic / combined-dataset options all apply.
    """
    if dataset_name is not None:
        return dataset_name
    task = get_model(model_name).task
    return "unified-segmentation" if task == "segmentation" else "unified-single"


def _parse_dataset_roots(value) -> list[Path] | None:
    """Turn the ``--dataset`` value into a list of :class:`Path`.

    Supports both repeated flags (``--dataset a --dataset b``) and a single
    comma-separated value (``--dataset a,b``).
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = []
        for v in value:
            parts.extend(p.strip() for p in str(v).split(",") if p.strip())
    else:
        parts = [p.strip() for p in str(value).split(",") if p.strip()]
    return [Path(p) for p in parts]


def _fmt_roots(dataset) -> str:
    """Human-friendly rendering of a dataset root (or list of roots)."""
    if isinstance(dataset, (list, tuple)):
        return ", ".join(str(p) for p in dataset)
    return str(dataset)


def _has_aug_flags(args) -> bool:
    """True if the user set any augmentation-related CLI flag."""
    names = (
        "aug_rotation_prob",
        "aug_color_prob",
        "aug_brightness",
        "aug_contrast",
        "aug_saturation",
        "aug_hue",
        "aug_context_scale_min",
        "aug_context_scale_max",
        "no_context_crop",
    )
    return any(getattr(args, n, None) is not None for n in names)


def _build_augment_config(args, base: AugmentationConfig | None) -> AugmentationConfig | None:
    """Build the :class:`AugmentationConfig` from CLI args (or ``None`` to disable).

    Augmentation is on by default (the recommended setting); ``--no-aug`` turns it
    off. Explicit flags override individual fields of ``base``.
    """
    if getattr(args, "no_aug", False):
        return None
    src = base if base is not None else AugmentationConfig()
    if not _has_aug_flags(args) and base is None:
        return src
    overrides = {}
    if args.aug_rotation_prob is not None:
        overrides["rotation_prob"] = args.aug_rotation_prob
    if args.aug_color_prob is not None:
        overrides["color_prob"] = args.aug_color_prob
    if args.aug_brightness is not None:
        overrides["brightness"] = (1 - args.aug_brightness, 1 + args.aug_brightness)
    if args.aug_contrast is not None:
        overrides["contrast"] = (1 - args.aug_contrast, 1 + args.aug_contrast)
    if args.aug_saturation is not None:
        overrides["saturation"] = (1 - args.aug_saturation, 1 + args.aug_saturation)
    if args.aug_hue is not None:
        overrides["hue"] = (-args.aug_hue, args.aug_hue)
    if args.aug_context_scale_min is not None or args.aug_context_scale_max is not None:
        lo = args.aug_context_scale_min if args.aug_context_scale_min is not None else src.context_scale_range[0]
        hi = args.aug_context_scale_max if args.aug_context_scale_max is not None else src.context_scale_range[1]
        overrides["context_scale_range"] = (lo, hi)
    if getattr(args, "no_context_crop", False):
        overrides["context_crop"] = False
    if not overrides:
        return src
    return src.with_overrides(**overrides)


def _build_synthetic_config(args, base: SyntheticConfig | None) -> SyntheticConfig | None:
    """Build the :class:`SyntheticConfig` from CLI args (or ``None`` to disable).

    Synthetic images are opt-in via ``--synthetic``. If a resumed config had it
    enabled, it is preserved unless ``--no-synthetic`` is given.
    """
    enabled = getattr(args, "synthetic", False)
    disabled = getattr(args, "no_synthetic", False)
    if disabled or (not enabled and (base is None or not base.enabled)):
        return None
    src = base if base is not None and base.enabled else SyntheticConfig(enabled=True)
    overrides = {"enabled": True}
    if args.synthetic_coins is not None:
        overrides["num_coins_range"] = (1, args.synthetic_coins)
    if args.synthetic_scale_min is not None or args.synthetic_scale_max is not None:
        lo = args.synthetic_scale_min if args.synthetic_scale_min is not None else src.scale_range[0]
        hi = args.synthetic_scale_max if args.synthetic_scale_max is not None else src.scale_range[1]
        overrides["scale_range"] = (lo, hi)
    if args.synthetic_backgrounds is not None:
        overrides["backgrounds_dir"] = Path(args.synthetic_backgrounds)
    if args.synthetic_background_size is not None:
        overrides["background_max_size"] = args.synthetic_background_size
    if args.synthetic_single_fill_min is not None or args.synthetic_single_fill_max is not None:
        lo = args.synthetic_single_fill_min if args.synthetic_single_fill_min is not None else src.single_coin_fill[0]
        hi = args.synthetic_single_fill_max if args.synthetic_single_fill_max is not None else src.single_coin_fill[1]
        overrides["single_coin_fill"] = (lo, hi)
    if args.synthetic_multi_margin is not None:
        overrides["multi_coin_margin"] = args.synthetic_multi_margin
    data = {
        "enabled": overrides.get("enabled", src.enabled),
        "backgrounds_dir": overrides.get("backgrounds_dir", src.backgrounds_dir),
        "num_coins_range": overrides.get("num_coins_range", src.num_coins_range),
        "scale_range": overrides.get("scale_range", src.scale_range),
        "single_coin_fill": overrides.get("single_coin_fill", src.single_coin_fill),
        "multi_coin_margin": overrides.get("multi_coin_margin", src.multi_coin_margin),
        "background_max_size": overrides.get("background_max_size", src.background_max_size),
        "template_roots": src.template_roots,
        "max_templates_per_class": src.max_templates_per_class,
    }
    return SyntheticConfig(**data)


def _build_dataset(
    dataset_name: str,
    dataset_roots,
    transform,
    config: TrainConfig,
    split: str | None,
    *,
    for_eval: bool = False,
    return_raw: bool = False,
):
    """Build a registered dataset, passing only the kwargs its factory accepts.

    ``dataset_roots`` may be a single directory or a list. Augmentation and
    synthetic images are only applied during training (``for_eval=False``).
    ``return_raw`` yields unresized samples for the dynamic per-batch collate.
    ``config.max_source_size`` pre-scales huge source images.
    """
    factory = get_dataset(dataset_name)
    kwargs = {
        "transform": transform,
        "limit": config.limit,
        "seed": config.seed,
        "test_split": config.test_split,
        "val_split": config.val_split,
        "return_raw": return_raw,
        "max_source_size": config.max_source_size,
    }
    if split is not None:
        kwargs["split"] = split
    if not for_eval:
        kwargs["augment"] = config.augment
        kwargs["synthetic"] = config.synthetic
        kwargs["synthetic_prob"] = config.synthetic_prob
        kwargs["synthetic_ratio"] = config.synthetic_ratio
    accepted = set(inspect.signature(factory).parameters)
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return factory(dataset_roots, **kwargs)


def _worker_init_fn(worker_id: int) -> None:
    """Seed a DataLoader worker's RNGs deterministically.

    The unified dataset draws synthetic-image and augmentation randomness from a
    single ``random.Random(seed)``. With multiple workers each worker forks from
    the *same* RNG state, so without this they would all generate identical
    synthetic samples. Re-seeding per worker id gives each worker an independent
    stream (no duplicates within an epoch), while keeping the base seed
    meaningful for reproducibility.
    """
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    base = getattr(ds, "seed", 0)
    # A per-worker offset keeps streams distinct; +1 so worker 0 differs from the
    # single-process (num_workers=0) stream, which uses the raw seed.
    ds._rng = random.Random(base + worker_id + 1)


def _num_workers_from_args(args) -> int:
    """Resolve the DataLoader worker count from ``--num-workers`` (or auto)."""
    if args.num_workers is not None:
        return max(0, int(args.num_workers))
    cpus = os.cpu_count() or 1
    return max(0, min(8, cpus - 2))


def _make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    collate_fn=None,
) -> DataLoader:
    """Build a DataLoader, wiring per-worker RNG seeding when multiprocessing."""
    kwargs = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    if collate_fn is not None:
        kwargs["collate_fn"] = collate_fn
    if num_workers > 0:
        kwargs["worker_init_fn"] = _worker_init_fn
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def _round_to_patch(value: int, patch_size: int = DINOV3_PATCH_SIZE) -> int:
    """Round ``value`` down to a multiple of ``patch_size`` (floor of one patch)."""
    return max(patch_size, (value // patch_size) * patch_size)


def _eval_img_size(config: TrainConfig, model_name: str | None = None) -> int:
    """The resolution validation/evaluation uses (dynamic sizing is train-only).

    For the segmentation task the size must be a multiple of the patch size, so
    it is rounded down (this mirrors the dynamic sampler, which only emits
    multiples of the patch size).
    """
    size = config.max_img_size if config.dynamic_img_size else config.img_size
    if model_name is not None and get_model(model_name).task == "segmentation":
        size = _round_to_patch(size)
    return size


def _make_train_val_loaders(
    dataset_name: str,
    dataset_roots,
    transform,
    config: TrainConfig,
    num_workers: int,
    model_name: str,
) -> tuple[DataLoader, DataLoader, int, int]:
    """Build train/val DataLoaders from a (possibly combined) dataset.

    Both splits are built separately so that images are split at the *image*
    level (raw datasets) or use the predefined folders (Roboflow OBB) — coins
    from the same source image never cross the train/val boundary.

    With ``--dynamic-img-size`` the train loader yields **raw** samples and a
    custom collate resizes each batch to a randomly sampled resolution; the val
    loader is always clean (no augmentation / synthetic) at a fixed resolution.

    Returns ``(train_loader, val_loader, n_train, n_val)``.
    """
    task = get_model(model_name).task
    num_classes = get_model(model_name).num_classes
    val_transform = _task_transform(model_name, _eval_img_size(config, model_name))

    if config.dynamic_img_size:
        train_ds = _build_dataset(dataset_name, dataset_roots, None, config, "train", return_raw=True)
        train_collate = make_dynamic_collate(
            task,
            patch_size=DINOV3_PATCH_SIZE,
            num_classes=num_classes,
            min_size=config.img_size,
            max_size=config.max_img_size,
            seed=config.seed,
        )
    else:
        train_ds = _build_dataset(dataset_name, dataset_roots, transform, config, "train")
        train_collate = None

    # Validation is always clean: no augmentation and no synthetic samples, so the
    # reported val metric reflects real-image performance (matching ``eval``).
    val_ds = _build_dataset(dataset_name, dataset_roots, val_transform, config, "val", for_eval=True)
    if len(train_ds) + len(val_ds) == 0:
        raise RuntimeError(f"No samples found in {dataset_roots}")
    train_loader = _make_loader(
        train_ds, config.batch_size, shuffle=True, num_workers=num_workers, collate_fn=train_collate
    )
    # Validation is small and clean; no worker seeding needed (no synthetic).
    val_loader = _make_loader(val_ds, config.batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, len(train_ds), len(val_ds)


def _make_eval_loader(
    dataset_name: str,
    dataset_roots,
    transform,
    config: TrainConfig,
    split: str | None,
    test: bool,
    num_workers: int,
) -> tuple[DataLoader, int]:
    """Build a DataLoader for evaluation.

    ``split`` (from ``--split``) takes precedence; otherwise ``test`` selects the
    deterministic/``test`` split, or ``val``. Augmentation and synthetic images
    are always disabled during evaluation.

    Returns ``(eval_loader, n_eval)``.
    """
    split_name = split if split is not None else ("test" if test else "val")
    eval_ds = _build_dataset(dataset_name, dataset_roots, transform, config, split_name, for_eval=True)
    if len(eval_ds) == 0:
        raise RuntimeError(f"No samples found in {dataset_roots}")
    loader = _make_loader(eval_ds, config.batch_size, shuffle=False, num_workers=num_workers)
    return loader, len(eval_ds)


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
    parser.add_argument(
        "--dataset",
        action="append",
        type=str,
        default=None,
        help=f"Dataset root; repeatable or comma-separated to combine datasets "
             f"(default: {DEFAULT_DATASET}).",
    )
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset kind from the registry (default: unified-single / unified-segmentation).")
    parser.add_argument("--split", type=str, default=None, help="Split to read for datasets with train/valid/test folders (e.g. test).")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone variant (e.g. dinov3-vits16 / dinov3-vitb16 / dinov3-vitl16). Default: the model's default backbone.")
    parser.add_argument("--img-size", type=int, default=None, help="Input resolution (default: 224; the minimum when --dynamic-img-size is set).")
    parser.add_argument("--max-img-size", type=int, default=None, help="Upper cap for the per-batch resolution with --dynamic-img-size, and the fixed resolution used for validation/eval (default: 512).")
    parser.add_argument("--dynamic-img-size", action="store_true", help="Sample a random input resolution per batch during training (between --img-size and --max-img-size, multiples of 16). Validation/eval use --max-img-size.")
    parser.add_argument("--max-source-size", type=int, default=None, help="Downscale source images whose longest side exceeds this (pixels) before cropping/augmenting; 0 disables. Default: 1000.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 16).")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker processes for parallel data/synthetic generation (default: auto, min(8, cpus-2)). 0 disables multiprocessing.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of samples (quick tests).")
    parser.add_argument("--val-split", type=float, default=None, help="Validation fraction (default: 0.2).")
    parser.add_argument("--test-split", type=float, default=None, help="Test fraction held out from the raw dataset (default: 0.2).")
    parser.add_argument("--device", type=str, choices=_DEVICE_CHOICES, default="auto", help="Device (default: auto).")
    parser.add_argument("--out", type=Path, default=None, help=f"Checkpoint/output dir (default: {trained_dir('<model>')}).")

    # -- data augmentation ---------------------------------------------------
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation.")
    parser.add_argument("--no-context-crop", action="store_true", help="Use the tight bounding-box crop instead of a context crop (single-coin).")
    parser.add_argument("--aug-rotation-prob", type=float, default=None, help="Probability of 90-degree rotation (default: 0.5).")
    parser.add_argument("--aug-color-prob", type=float, default=None, help="Probability of color jitter (default: 0.5).")
    parser.add_argument("--aug-brightness", type=float, default=None, help="Brightness jitter half-range (default: 0.2).")
    parser.add_argument("--aug-contrast", type=float, default=None, help="Contrast jitter half-range (default: 0.2).")
    parser.add_argument("--aug-saturation", type=float, default=None, help="Saturation jitter half-range (default: 0.2).")
    parser.add_argument("--aug-hue", type=float, default=None, help="Hue jitter half-range (default: 0.05).")
    parser.add_argument("--aug-context-scale-min", type=float, default=None, help="Context-crop side multiplier, min (default: 1.5).")
    parser.add_argument("--aug-context-scale-max", type=float, default=None, help="Context-crop side multiplier, max (default: 3.0).")

    # -- synthetic images ----------------------------------------------------
    parser.add_argument("--synthetic", action="store_true", help="Enable on-the-fly synthetic coin-on-table images.")
    parser.add_argument("--no-synthetic", action="store_true", help="Disable synthetic images (overrides a resumed config).")
    parser.add_argument("--synthetic-prob", type=float, default=None, help="Fraction of samples replaced by synthetic ones (default: 0.3 when --synthetic is set).")
    parser.add_argument("--synthetic-ratio", type=float, default=None, help="Synthetic samples added per real sample each epoch (expands the epoch; takes precedence over --synthetic-prob).")
    parser.add_argument("--synthetic-coins", type=int, default=None, help="Max coins per synthetic multi-coin image (default: 4).")
    parser.add_argument("--synthetic-scale-min", type=float, default=None, help="Synthetic coin side as fraction of background, min (default: 0.12).")
    parser.add_argument("--synthetic-scale-max", type=float, default=None, help="Synthetic coin side as fraction of background, max (default: 0.25).")
    parser.add_argument("--synthetic-single-fill-min", type=float, default=None, help="Single-coin synthetic: coin fill fraction of frame, min (default: 0.30).")
    parser.add_argument("--synthetic-single-fill-max", type=float, default=None, help="Single-coin synthetic: coin fill fraction of frame, max (default: 0.50).")
    parser.add_argument("--synthetic-multi-margin", type=float, default=None, help="Multi-coin synthetic: background margin around the coins as a fraction of their bbox (default: 0.25).")
    parser.add_argument("--synthetic-backgrounds", type=Path, default=None, help="Background (table) image directory (default: datasets/backgrounds).")
    parser.add_argument("--synthetic-background-size", type=int, default=None, help="Max dimension of loaded background images (downsampled in memory; default: 1024). 0 disables downsampling.")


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

    # ``--dataset`` may be repeated / comma-separated; otherwise keep ``base``.
    dataset = _parse_dataset_roots(getattr(args, "dataset", None)) or src.dataset

    # When synthetic images are enabled but the user did not give an explicit
    # probability/ratio, use a sensible default so ``--synthetic`` actually has an
    # effect (otherwise synthetic_prob stays 0.0 and no sample is replaced).
    synthetic_prob = pick("synthetic_prob", src.synthetic_prob)
    synthetic_ratio = pick("synthetic_ratio", src.synthetic_ratio)
    if getattr(args, "synthetic", False):
        if args.synthetic_ratio is not None:
            # "Expand" mode: add ``ratio`` synthetic samples per real sample each
            # epoch. This supersedes the replace-mode probability.
            synthetic_ratio = args.synthetic_ratio
            synthetic_prob = 0.0
        elif args.synthetic_prob is not None:
            synthetic_prob = args.synthetic_prob
        elif synthetic_prob == 0.0 and synthetic_ratio == 0.0:
            synthetic_prob = 0.3

    # ``dynamic_img_size`` is a store_true flag (default False), so ``pick``
    # would override a resumed True. Preserve the base value unless the flag is
    # explicitly set.
    dynamic_img_size = getattr(args, "dynamic_img_size", False) or src.dynamic_img_size

    return TrainConfig(
        dataset=dataset,
        weights=weights,
        backbone=backbone,
        img_size=pick("img_size", src.img_size),
        max_img_size=pick("max_img_size", src.max_img_size),
        dynamic_img_size=dynamic_img_size,
        max_source_size=pick("max_source_size", src.max_source_size),
        batch_size=pick("batch_size", src.batch_size),
        epochs=pick("epochs", src.epochs),
        lr=pick("lr", src.lr),
        val_split=pick("val_split", src.val_split),
        test_split=pick("test_split", src.test_split),
        limit=pick("limit", src.limit),
        unfreeze_backbone=pick("unfreeze_backbone", src.unfreeze_backbone),
        seed=pick("seed", src.seed),
        augment=_build_augment_config(args, src.augment),
        synthetic=_build_synthetic_config(args, src.synthetic),
        synthetic_prob=synthetic_prob,
        synthetic_ratio=synthetic_ratio,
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

    dataset_name = _dataset_kind(model_name, args.dataset_name)
    num_workers = _num_workers_from_args(args)
    train_loader, val_loader, n_train, n_val = _make_train_val_loaders(
        dataset_name,
        config.dataset,
        _task_transform(model_name, config.img_size),
        config,
        num_workers,
        model_name,
    )
    print(f"[data] {n_train + n_val} samples from {_fmt_roots(config.dataset)} ({dataset_name})")
    print(f"[data] train: {n_train} | val: {n_val}")
    if num_workers > 0:
        print(f"[data] num_workers: {num_workers}")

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
        dataset_kind=dataset_name,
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

    dataset_name = _dataset_kind(model_name, args.dataset_name)
    eval_loader, n_eval = _make_eval_loader(
        dataset_name,
        config.dataset,
        _task_transform(model_name, _eval_img_size(config, model_name)),
        config,
        args.split,
        args.test,
        _num_workers_from_args(args),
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
