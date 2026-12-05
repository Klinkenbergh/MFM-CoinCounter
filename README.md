CoinCollector Prototype
=======================

Just a prototype, majority of code AI generated.

Trains euro-coin models on top of a frozen DINOv3 backbone. It ships two models
(`dino-single` for single-coin classification, `dino-seg` for per-patch
segmentation) and supports three DINOv3 backbone sizes (small / base / large).

# Setup

You need the dataset(s) and the DINOv3 checkpoints.

**Dataset** — download from
https://www.kaggle.com/datasets/janstaffa/euro-coins-dataset and extract it into
`datasets/euro-coins-dataset` (that dir should have `images` and `labels` subdirs
from the archive). This is the raw multi-coin dataset; single-coin crops are cut
**on the fly in memory** and split deterministically at the image level, so no
pre-cropped `single_coin/` directory is required.

**Optional held-out dataset** — `datasets/euro-coin-detection-tfngl` from
https://universe.roboflow.com/euro-currency/euro-coin-detection-tfngl (pick
YoloV5 OBB; the dir should contain `test`, `train` and `valid` subdirs). It is a
*different* dataset you can evaluate on for a domain-gap check.

**DINOv3 weights** — all three backbone sizes use the HuggingFace safetensors
release (https://huggingface.co/Shio-Koube/Dinov3-reupload/tree/main):

| Backbone name   | timm model                | embed dim | weights path |
|-----------------|---------------------------|-----------|--------------|
| `dinov3-vits16` | `vit_small_patch16_dinov3`| 384       | `models/dinov3_src/dinov3-vits16-pretrain-lvd1689m/model.safetensors` |
| `dinov3-vitb16` | `vit_base_patch16_dinov3` | 768       | `models/dinov3_src/dinov3-vitb16-pretrain-lvd1689m/model.safetensors` |
| `dinov3-vitl16` | `vit_large_patch16_dinov3`| 1024      | `models/dinov3_src/dinov3-vitl16-pretrain-lvd1689m/model.safetensors` |

The legacy Meta checkpoint `models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`
is still supported (the default for the base model) for backward compatibility.

# Usage

The package ships a `coin_cntr` CLI (run through `uv`). Subcommands are generated
from the model registry: each model has `train` and `eval`, plus a top-level
`crop` command.

```shell
# --- Classification (dino-single) ---------------------------------------------
# Train the single-coin classifier (linear probing on a frozen DINOv3 backbone).
# Defaults to the raw euro-coins-dataset; crops are cut on the fly and split
# deterministically at the image level (seed 0, test 0.2 / val 0.2).
uv run coin_cntr dino-single train --epochs 10

# Keep only the best checkpoint instead of one per epoch
uv run coin_cntr dino-single train --epochs 10 --save-best

# Train the same classifier on a different backbone size (S/B/L). The weights
# default to that variant's safetensors and checkpoints go to
# models/trained/dino-single-dinov3-vitl16 by default.
uv run coin_cntr dino-single train --backbone dinov3-vitl16 --epochs 10 --save-best

# Evaluate the latest checkpoint on the deterministic validation split
uv run coin_cntr dino-single eval

# Evaluate on the deterministic held-out test split (image level, seed 0)
uv run coin_cntr dino-single eval --test

# --- Segmentation (dino-seg) --------------------------------------------------
# Train the per-patch segmentation model. Defaults to the raw euro-coins-dataset
# (unified-segmentation) with the same deterministic split as dino-single.
uv run coin_cntr dino-seg train --epochs 10 --save-best

# Evaluate on the deterministic validation / test split
uv run coin_cntr dino-seg eval
uv run coin_cntr dino-seg eval --test

# --- Cross-dataset / Roboflow -------------------------------------------------
# Evaluate a classifier on a held-out Roboflow OBB split (a different dataset,
# shows the domain gap between the two sources)
uv run coin_cntr dino-single eval \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-detection \
  --split test --test

# Train dino-seg on a Roboflow OBB split (which has its own train/valid/test
# folders)
uv run coin_cntr dino-seg train \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-segmentation \
  --split train

# --- Utilities ----------------------------------------------------------------
# Cut a multi-coin YOLO dataset into single-coin crops
uv run coin_cntr crop --dataset datasets/euro-coins-dataset --out single_coin

# List all models/subcommands
uv run coin_cntr --help
```

Useful flags:

* `--dataset` is repeatable and/or comma-separated; several dataset roots are
  combined into one unified dataset (any mix of formats). Default:
  `datasets/euro-coins-dataset`.
* `--dataset-name` selects the dataset kind from the registry. Defaults to
  `unified-single` (classification) / `unified-segmentation` (segmentation); the
  legacy kinds `single-coin`, `euro-coin-detection`,
  `euro-coin-segmentation`, `euro-coin-raw-segmentation` are also available.
* `--backbone` switches the backbone size (`dinov3-vits16`, `dinov3-vitb16`,
  `dinov3-vitl16`); the checkpoint dir becomes `models/trained/<model>-<backbone>`.
* `--split` picks a `train`/`valid`/`test` directory for folder-based datasets.
* `--test-split`/`--val-split` set the deterministic image-level split fractions.
* `--test` evaluates the held-out test split (for raw datasets this is the
  deterministic image-level test split; for folder-based datasets it evaluates the
  whole selected split).
* Data augmentation (`--no-aug`, `--no-context-crop`, `--aug-*`) and on-the-fly
  synthetic images (`--synthetic`, `--synthetic-prob`, `--synthetic-coins`) are
  configurable for the unified datasets.
* Checkpoints store the per-epoch training/validation history, so the learning
  curves can be re-drawn on load without re-training.

# Notebooks

To execute a notebook, run

```shell
uv run jupyter nbconvert --to notebook --execute --inplace \
  notebooks/coin_classification_results.ipynb
```

Two notebooks are available: `coin_classification_results.ipynb` (dino-single) and
`coin_segmentation_results.ipynb` (dino-seg). By default they **load** the saved
checkpoint (`MODE = "load"` at the top) and its recorded history, skipping the
slow re-training; set `MODE = "train"` to train in-memory instead. The
classification notebook plots the learning curves, correct/incorrect predictions
and a confusion matrix, then evaluates the deterministic held-out test split of
the same raw dataset (and compares the S/B/L backbones). The segmentation
notebook does the same for the per-patch model.
