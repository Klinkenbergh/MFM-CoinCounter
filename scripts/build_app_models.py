#!/usr/bin/env python
"""Build the Flutter app's bundled model set + registry.

Exports every model listed below to a **static** ONNX at its own fixed input
size and writes a ``models.json`` registry capturing each model's training
configuration, so the app can:

* enumerate the shipped models,
* pick the right preprocessing (``aspect_pad`` for every model — the current
  pipeline always uses aspect-preserving resize + edge-pad),
* use the model's training/eval input size.

The input size is **fixated** per model rather than dynamic: the DINOv3 rotary
position embedding bakes the grid size into the exported graph, so a single
ONNX is only correct at its trace size (verified in the notebook). A static
export is exact at its own size, so each model ships one file at its eval size.

All registry metadata is read straight from each checkpoint's ``training_meta``
(new checkpoints record the full run: resolved backbone, real/synthetic counts,
dataset roots, sizing params). There is no fallback to re-deriving it from the
config or rebuilding the dataset.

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
# Each entry maps a bundled model id to its checkpoint. The ``id`` is the full
# training-regime name (backbone + sizing + effort) and is used as the asset
# dir name; ``name`` is the short, user-facing label shown in the app UI (the
# full details are in the model stats card). ``preprocess`` defaults to
# ``aspect_pad`` — every model now goes through the aspect-preserving +
# edge-pad pipeline.
APP_MODELS: list[dict] = [
    {
        "id": "dino-single-s-dyn512-e10-r3",
        "name": "s-dynamic",
        "checkpoint": Path("models/trained/dino-single-s-dyn512-e10-r3/best.pt"),
        "preprocess": None,  # auto: aspect_pad (current pipeline)
    },
    {
        "id": "dino-single-s-s256-e5-r3",
        "name": "s-static",
        "checkpoint": Path("models/trained/dino-single-s-s256-e5-r3/best.pt"),
        "preprocess": None,  # auto: aspect_pad (current pipeline)
    },
]

#: The model the app selects by default.
DEFAULT_MODEL = "dino-single-s-dyn512-e10-r3"


def _resolve_backbone(training_meta: dict) -> str:
    """Return the backbone name recorded in the checkpoint's training metadata."""
    backbone = training_meta.get("model", {}).get("backbone")
    if not backbone:
        raise ValueError("checkpoint training_meta is missing 'model.backbone'")
    return backbone


def _manifest_training(cfg: TrainConfig, training_meta: dict) -> dict:
    """Collapse the known training params into a compact registry record.

    The example counts and dataset roots come straight from the checkpoint's
    ``training_meta`` ``dataset`` block. ``max_img_size`` is only reported for
    dynamic-sizing runs (``null`` for fixed-size runs).
    """
    ds = training_meta.get("dataset", {})
    return {
        "img_size": cfg.img_size,
        "max_img_size": cfg.max_img_size if cfg.dynamic_img_size else None,
        "dynamic_img_size": bool(cfg.dynamic_img_size),
        "max_source_size": cfg.max_source_size,
        "synthetic_enabled": cfg.synthetic is not None,
        "synthetic_ratio": cfg.synthetic_ratio,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "dataset": "unified",
        "training_set": ds.get("roots", []),
        "n_real": ds.get("n_train_real"),
        "n_synthetic": ds.get("n_synthetic_per_epoch"),
    }


def _preprocess_for(cfg: TrainConfig, override: str | None) -> str:
    """Choose the app preprocessing mode for a model.

    Every model trained through the current pipeline uses the aspect-preserving
    resize + edge-pad transform (:func:`build_transforms`), regardless of static
    or dynamic sizing. ``override`` still wins when set.
    """
    if override:
        return override
    return "aspect_pad"


def _fixed_input_size(cfg: TrainConfig) -> int:
    """The size the model is fixated at in the app.

    Dynamic-sizing runs evaluate at ``max_img_size``; fixed runs at ``img_size``.
    """
    return cfg.max_img_size if cfg.dynamic_img_size else cfg.img_size


def build_model_entry(
    spec: dict, app_assets: Path, device: torch.device, skip_parity: bool, parity_samples: int
) -> dict:
    """Export one model to static ONNX at its fixed size and return its registry entry."""
    model_id = spec["id"]
    ckpt_path = Path(spec["checkpoint"])
    if not ckpt_path.exists():
        raise SystemExit(f"[{model_id}] checkpoint not found: {ckpt_path}")

    # Load the checkpoint once to get the recorded training metadata + history.
    ckpt = load_checkpoint(ckpt_path, torch.device("cpu"))

    training_meta = ckpt.get("training_meta")
    if training_meta is None:
        raise SystemExit(
            f"[{model_id}] checkpoint has no 'training_meta': {ckpt_path}\n"
            "  Re-train the model — new checkpoints record full training metadata."
        )

    model, cfg = build_model_from_checkpoint(ckpt_path, device)
    backbone = _resolve_backbone(training_meta)
    fixed_size = _fixed_input_size(cfg)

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

    training = _manifest_training(cfg, training_meta)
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
