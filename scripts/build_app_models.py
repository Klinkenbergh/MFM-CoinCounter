#!/usr/bin/env python
"""Build the Flutter app's bundled model set + registry.

Exports every model listed below to a **static** ONNX at its own fixed input
size and writes a ``models.json`` registry capturing each model's training
configuration, so the app can:

* enumerate the shipped models,
* pick the right preprocessing (``squash`` for the old fixed-size runs,
  ``aspect_pad`` for the aspect-preserving + edge-pad runs),
* use the model's training/eval input size.

The input size is **fixated** per model rather than dynamic: the DINOv3 rotary
position embedding bakes the grid size into the exported graph, so a single
ONNX is only correct at its trace size (verified in the notebook). A static
export is exact at its own size, so each model ships one file at its eval size.

The ``.onnx`` files are written under
``flutter-app/android/app/src/main/assets/models/<id>/model.onnx`` and are
**git-ignored** (large binaries) — regenerate them with this script. The
``models.json`` registry is small and should be checked in (``git add -f`` if
the app dir is git-ignored).

Usage
-----
    uv run python scripts/build_app_models.py
    uv run python scripts/build_app_models.py --app-dir flutter-app
    uv run python scripts/build_app_models.py --checkpoint <path> --id <id> --name "<Name>"

See ``agents/flutter-app/app.md`` for the app and export pipeline.

Extra packages needed (not in the project's core deps)::

    uv pip install onnx onnxscript onnxruntime onnxconverter-common
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from coin_cntr.checkpoint import load_checkpoint
from coin_cntr.config import TrainConfig

from export_onnx import build_model_from_checkpoint, export_onnx, run_parity

# --------------------------------------------------------------------------- #
# Model set
# --------------------------------------------------------------------------- #
# Each entry maps a bundled model id to its checkpoint. ``preprocess`` defaults
# to ``aspect_pad`` for runs that used dynamic sizing (the new pipeline) and
# ``squash`` for the older fixed-size runs; set it explicitly to override.
#
# The ids/names describe the *training* regime:
#   * ``fixed-size`` — the original run, trained at a fixed 160 (squash).
#   * ``dyn-size``   — the aspect-preserving + edge-pad run with dynamic sizing
#     (evaluated at 512) and 1:3 synthetic expansion.
APP_MODELS: list[dict] = [
    {
        "id": "fixed-size",
        "name": "fixed-size",
        "checkpoint": Path("models/trained/dino-single-dinov3-vits16/best.pt"),
        "preprocess": None,  # auto: squash (fixed-size, pre aspect-pad pipeline)
    },
    {
        "id": "dyn-size",
        "name": "dyn-size",
        "checkpoint": Path("models/trained/compare/dino-single-dinov3-vits16-syn3/best.pt"),
        "preprocess": None,  # auto: aspect_pad (dynamic-sizing pipeline)
    },
]

#: The model the app selects by default.
DEFAULT_MODEL = "fixed-size"


def _resolve_backbone(cfg: TrainConfig, model_name: str, training_meta: dict | None = None) -> str:
    """Return the backbone name actually used for a model.

    When the checkpoint carries ``training_meta`` (new checkpoints) the resolved
    backbone is read straight from it; otherwise it is re-derived from the config
    (backbone arg → inferred from the weights path → the model's default).
    """
    if training_meta is not None:
        meta_backbone = training_meta.get("model", {}).get("backbone")
        if meta_backbone:
            return meta_backbone
    from coin_cntr.models.base import get_model
    from coin_cntr.config import infer_backbone_from_weights

    spec = get_model(model_name)
    return cfg.backbone or infer_backbone_from_weights(cfg.weights) or spec.backbone


def _recorded(raw: dict, key: str) -> bool:
    """True if the raw checkpoint config recorded ``key``."""
    return key in raw


def _manifest_training(
    cfg: TrainConfig, raw: dict, training_meta: dict | None, counts: tuple[int, int, list[str]]
) -> dict:
    """Collapse the known training params into a compact registry record.

    Only reports a sizing param if the checkpoint actually recorded it — the old
    fixed-size runs predate ``max_img_size`` / ``max_source_size``, so those are
    reported as ``null`` rather than their (meaningless) dataclass defaults.

    When the checkpoint carries ``training_meta`` (new checkpoints) the computed
    facts — the real / synthetic example counts and the dataset roots — are read
    straight from it. Otherwise they fall back to ``counts``, the train split
    reproduced from the config (see :func:`_training_counts`). Both shipped
    models were trained on the **unified** dataset pipeline.
    """
    if training_meta is not None:
        ds = training_meta.get("dataset", {})
        n_real = ds.get("n_train_real")
        n_synthetic = ds.get("n_synthetic_per_epoch")
        roots = ds.get("roots", [])
    else:
        n_real, n_synthetic, roots = counts

    return {
        "img_size": cfg.img_size,
        "max_img_size": cfg.max_img_size if _recorded(raw, "max_img_size") else None,
        "dynamic_img_size": bool(cfg.dynamic_img_size),
        "max_source_size": cfg.max_source_size if _recorded(raw, "max_source_size") else None,
        "synthetic_enabled": cfg.synthetic is not None,
        "synthetic_ratio": cfg.synthetic_ratio,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "dataset": "unified",
        "training_set": roots,
        "n_real": n_real,
        "n_synthetic": n_synthetic,
    }


def _preprocess_for(cfg: TrainConfig, override: str | None) -> str:
    """Choose the app preprocessing mode for a model.

    The old fixed-size runs (pre aspect-pad pipeline) used a squashing square
    resize; the dynamic-sizing runs use aspect-preserving resize + edge pad.
    """
    if override:
        return override
    return "aspect_pad" if cfg.dynamic_img_size else "squash"


def _fixed_input_size(cfg: TrainConfig) -> int:
    """The size the model is fixated at in the app.

    Dynamic-sizing runs evaluate at ``max_img_size``; fixed runs at ``img_size``.
    """
    return cfg.max_img_size if cfg.dynamic_img_size else cfg.img_size


def _training_counts(cfg: TrainConfig, model_name: str) -> tuple[int, int, list[str]]:
    """Reproduce the train split to report real / synthetic per-epoch counts.

    Both shipped models were trained through the **unified** dataset pipeline
    (``unified-single`` for classification, ``unified-segmentation`` for
    segmentation). Rebuilding the train split from the checkpoint's config gives
    the exact real-sample count (``_n_real``) and the number of synthetic samples
    appended each epoch (``_synthetic_count``), plus the source dataset roots.
    """
    from coin_cntr.data.unified import UnifiedSegmentationDataset, UnifiedSingleCoinDataset
    from coin_cntr.models.base import get_model

    if isinstance(cfg.dataset, (list, tuple)):
        roots = [str(p) for p in cfg.dataset]
    else:
        roots = [str(cfg.dataset)]

    ds_cls = (
        UnifiedSegmentationDataset
        if get_model(model_name).task == "segmentation"
        else UnifiedSingleCoinDataset
    )
    ds = ds_cls(
        cfg.dataset,
        split="train",
        seed=cfg.seed,
        test_split=cfg.test_split,
        val_split=cfg.val_split,
        augment=cfg.augment,
        synthetic=cfg.synthetic,
        synthetic_prob=cfg.synthetic_prob,
        synthetic_ratio=cfg.synthetic_ratio,
        max_source_size=cfg.max_source_size,
    )
    return ds._n_real, ds._synthetic_count, roots


def build_model_entry(
    spec: dict, app_assets: Path, device: torch.device, skip_parity: bool, parity_samples: int
) -> dict:
    """Export one model to static ONNX at its fixed size and return its registry entry."""
    model_id = spec["id"]
    ckpt_path = Path(spec["checkpoint"])
    if not ckpt_path.exists():
        raise SystemExit(f"[{model_id}] checkpoint not found: {ckpt_path}")

    # Load the checkpoint once to get the model name + recorded history.
    ckpt = load_checkpoint(ckpt_path, torch.device("cpu"))
    model_name = ckpt.get("model_name", "dino-single")

    model, cfg = build_model_from_checkpoint(ckpt_path, device)
    training_meta = ckpt.get("training_meta")
    backbone = _resolve_backbone(cfg, model_name, training_meta)
    fixed_size = _fixed_input_size(cfg)
    # Only rebuild the train split (to recover the real/synthetic counts) when
    # the checkpoint predates ``training_meta``; otherwise read them from it.
    counts = _training_counts(cfg, model_name) if training_meta is None else (0, 0, [])

    # Write the static ONNX (at the model's fixed size) under the Android assets.
    out = app_assets / "models" / model_id / "model.onnx"
    print(f"[{model_id}] exporting {backbone} @ {fixed_size} -> {out}")
    export_onnx(model, out, fixed_size, batch=1)

    if not skip_parity:
        run_parity(model, out, Path("datasets/euro-coins-dataset"), fixed_size,
                   device, parity_samples)

    hist = dict(ckpt.get("history", {}))
    best_val = max(hist.get("val_acc", [0.0])) if hist.get("val_acc") else None
    best_val = round(best_val, 3) if best_val is not None else None

    training = _manifest_training(cfg, ckpt.get("config", {}), training_meta, counts)
    entry = {
        "id": model_id,
        "name": spec["name"],
        "asset": f"models/{model_id}/model.onnx",
        "backbone": backbone,
        "val_acc": best_val,
        "preprocess": _preprocess_for(cfg, spec.get("preprocess")),
        "input_size": fixed_size,
        "training": training,
    }
    print(f"[{model_id}] input_size={fixed_size}  preprocess={entry['preprocess']}  "
          f"val_acc={best_val}  n_real={training['n_real']}  "
          f"n_synthetic={training['n_synthetic']}")
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=Path("flutter-app"),
                        help="Flutter app root (default: flutter-app).")
    parser.add_argument("--device", type=str, default="cpu", help="Device for the PyTorch model.")
    parser.add_argument("--parity-samples", type=int, default=4,
                        help="Number of crops to compare (default: 4).")
    parser.add_argument("--skip-parity", action="store_true", help="Only export; skip parity.")
    # Allow overriding the model set from the CLI (for one-off exports).
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Export a single extra model from this checkpoint.")
    parser.add_argument("--id", type=str, default=None, help="Id for the single-export model.")
    parser.add_argument("--name", type=str, default=None, help="Display name for the single export.")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    assets = args.app_dir / "android" / "app" / "src" / "main" / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    models = list(APP_MODELS)
    if args.checkpoint:
        if not args.id or not args.name:
            raise SystemExit("--checkpoint requires --id and --name")
        models.append({
            "id": args.id, "name": args.name, "checkpoint": args.checkpoint, "preprocess": None,
        })

    entries = []
    for spec in models:
        entries.append(build_model_entry(spec, assets, device, args.skip_parity,
                                         args.parity_samples))

    registry = {
        "default_model": DEFAULT_MODEL,
        "models": entries,
    }
    reg_path = assets / "models" / "models.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n")
    print(f"[registry] wrote {reg_path} ({len(entries)} models, default={DEFAULT_MODEL})")
    print(f"[registry] regenerated app .onnx files under {assets / 'models'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
