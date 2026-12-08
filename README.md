CoinCollector Prototype
=======================

Just a prototype, majority of code AI generated.

Trains euro-coin models on top of a frozen DINOv3 backbone. It ships two models
(`dino-single` for single-coin classification, `dino-seg` for per-patch
segmentation) and supports three DINOv3 backbone sizes (small / base / large).

The repo has three parts:

* **Training / evaluation** — the `coin_cntr` Python package (`src/coin_cntr/`),
  driven by a CLI.
* **Labeling tool** (`dataset-app/`) — turn raw photos of coins into a labeled
  YOLO dataset you can train on.
* **Android app** (`flutter-app/`) — run the trained classifier on a phone.

Each part is independent; you only need the one you're using.

---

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
release:

| Backbone name   | timm model                | embed dim | weights path |
|-----------------|---------------------------|-----------|--------------|
| `dinov3-vits16` | `vit_small_patch16_dinov3`| 384       | `models/dinov3_src/dinov3-vits16-pretrain-lvd1689m/model.safetensors` |
| `dinov3-vitb16` | `vit_base_patch16_dinov3` | 768       | `models/dinov3_src/dinov3-vitb16-pretrain-lvd1689m/model.safetensors` |
| `dinov3-vitl16` | `vit_large_patch16_dinov3`| 1024      | `models/dinov3_src/dinov3-vitl16-pretrain-lvd1689m/model.safetensors` |

The legacy Meta checkpoint `models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`
is still supported (the default for the base model) for backward compatibility, taken from
https://huggingface.co/Shio-Koube/Dinov3-reupload/tree/main (does not require access request
unlike the official facebook repo).

Install the Python environment with **uv**:

```shell
uv sync                    # install runtime + dev deps
uv run coin_cntr --help    # confirm the CLI is wired up
```

---

# Training & evaluation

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
# Cut a multi-coin YOLO dataset into single-coin crops, deprecated
uv run coin_cntr crop --dataset datasets/euro-coins-dataset --out single_coin

# List all models/subcommands
uv run coin_cntr --help
```

## Augmentation & synthetic data

The unified datasets apply **augmentation on by default** and can mix in
**on-the-fly synthetic** coin-on-table images (useful when your real dataset is
small). These are all CLI flags:

```shell
# Turn augmentation off
uv run coin_cntr dino-single train --no-aug

# Combine several datasets into one training set (repeatable and/or comma-separated)
uv run coin_cntr dino-single train \
  --dataset datasets/euro-coins-dataset,datasets/custom-coin-ds \
  --dataset datasets/euro-coin-detection-tfngl

# Add synthetic images: replace 30% of each epoch with synthetic samples
uv run coin_cntr dino-single train --synthetic --synthetic-prob 0.3

# ...or expand each epoch with 5x fresh synthetic samples per real sample
uv run coin_cntr dino-single train --synthetic --synthetic-ratio 5

# Multi-coin segmentation with synthetic full images (up to 6 coins each)
uv run coin_cntr dino-seg train \
  --synthetic --synthetic-prob 0.4 --synthetic-coins 6

# The CPU data pipeline is often the bottleneck with synthetic images — use workers
uv run coin_cntr dino-single train --synthetic --synthetic-ratio 5 --num-workers 8
```

Two ways to mix synthetic images: `--synthetic-prob` *replaces* a fraction of
each epoch (the epoch stays the same size); `--synthetic-ratio` *expands* the
epoch by appending `ratio` fresh synthetic samples per real sample. Validation
always uses clean real data (no augmentation or synthetic samples).

## Useful flags

* `--dataset` is repeatable and/or comma-separated; several dataset roots are
  combined into one unified dataset (any mix of formats). Default:
  `datasets/euro-coins-dataset`.
* `--dataset-name` selects the dataset kind from the registry. Defaults to
  `unified-single` (classification) / `unified-segmentation` (segmentation); the
  legacy kinds `single-coin`, `euro-coin-detection`, `euro-coin-segmentation`,
  `euro-coin-raw-segmentation` are also available.
* `--backbone` switches the backbone size (`dinov3-vits16`, `dinov3-vitb16`,
  `dinov3-vitl16`); the checkpoint dir becomes `models/trained/<model>-<backbone>`.
* `--split` picks a `train`/`valid`/`test` directory for folder-based datasets.
* `--test-split`/`--val-split` set the deterministic image-level split fractions.
* `--test` evaluates the held-out test split (for raw datasets this is the
  deterministic image-level test split; for folder-based datasets it evaluates the
  whole selected split).
* `--no-aug`, `--no-context-crop`, `--aug-*`, `--synthetic`, `--synthetic-*`
  control augmentation and synthetic images (see above).
* Checkpoints store the per-epoch training/validation history, so the learning
  curves can be re-drawn on load without re-training.

---

# Labeling your own coin photos (dataset-app)

The `dataset-app/` tool turns raw multi-coin photos into a labeled YOLO dataset
that the training code can consume directly. It detects coins (classical circle
detection), pre-classifies them by color (copper / gold / bimetallic), and gives
you a **web app** to review and correct the detections, then exports a dataset.
Because the photos are consecutive shots of the same layout, it groups them into
**scenes** and lets you label just one reference image per scene — denominations
propagate to the matching coins in the other photos.


The raw images need to be stored in `datasets/custom-coin-ds/raw-images`. It will 
generate outputs inside the subdir `labels` (it will also create a images dir, but
that is just a symlink - idk if it works on windows or mac).

```shell
cd dataset-app
uv sync                          # install deps (numpy, pillow, opencv, fastapi, uvicorn)
uv run uvicorn app.server:app --reload   # web app at http://127.0.0.1:8000/
```

The app works on `datasets/custom-coin-ds` by default: raw photos in
`raw-images/`, in-progress labels in `dataset-app/data/labels/`, and the exported
dataset written back to `datasets/custom-coin-ds/`. The UI walks you through
detect → correct circles → assign denomination → **Mark done** → **Export**.
Only images marked done are exported.

There's also a CLI (`uv run python -m app.cli <cmd>`) with `detect`, `test`
(evaluate against a labeled dataset), `export`, `scenes`, `analyze` (run
cross-view correspondence on a scene), and `rematch`. See
`dataset-app/README.md` for the full reference and keyboard shortcuts.

Once exported, use the dataset as another root in training:

```shell
uv run coin_cntr dino-single train \
  --dataset datasets/euro-coins-dataset,datasets/custom-coin-ds --epochs 10
```

## WebUI usage

Please note this app is WIP and not all features are fully functional. It works,
but could be better. The idea is to take multiple photos from the same scene
of coins, but of different angles. The webui will automatically group these
images into scenes based off timestamps (max time diff might need to be changed).

You can label each image individually. When opening it the first time, a 
pre-classification is run to detect and roughly label the coins (this might
need fine-tuning, it was tested/hardcoded for a small dataset and might not
work well for images with different lighting). You can correct the labels
and mark the image as done once you are finished.

For the scenes, you should pick a high-quality image as your reference and label
it manually. Select the scene, select the image in the dropdown and press the
"ref" button next to it to mark this as the reference. Click analyze to run
all images to a correspondence-analysis and the coin-detector. It will try
to match the coins on the reference image with all other images in the label
by finding a matching transformation.

This won't work for all images, so go through them and mark correct ones as done.
The other images, delete the invalid markings and mark the missing coins - you do
not need to label them. Just draw a circle around them. Once done for all images,
press the re-match button. It will re-match the coins for all unfinished images
with the reference and propagate the labels. Verify them again and mark as done.

To save the dataset, hit export. It will be written into the dataset directory.
Also note, watch the web console for the "re-match", if the number of coins labels
does not match, there will be an error message.

---

# Running the classifier on a phone (flutter-app)

The `flutter-app/` is an Android app that runs the `dino-single` classifier
on-device (via ONNX Runtime) and reports the predicted denomination plus latency.

First, export the trained model to ONNX (all local, no cloud). The exported
model takes an already-normalized `[1,3,160,160]` tensor, matching training:

```shell
uv run python scripts/export_onnx.py                     # fp32 -> models/trained/dino-single-dinov3-vits16/model.onnx
uv run python scripts/export_onnx.py --quantize fp16     # halve the size (needs fp16 input)
```

Extra packages are needed for the export (not in the core deps):

```shell
uv pip install onnx onnxscript onnxruntime onnxconverter-common
```

The `model.onnx` is bundled into the app at
`flutter-app/android/app/src/main/assets/model.onnx` (git-ignored). Then build and
install:

```shell
cd flutter-app
flutter pub get
flutter build apk --debug
adb install build/app/outputs/flutter-apk/app-debug.apk
```

**Tests:**

```shell
cd flutter-app
flutter test                                   # unit tests (label mapping, result parsing)
flutter test integration_test/inference_test.dart -d <device>   # on-device parity vs the Python reference
```

The app is single-coin only (pick or photograph one crop). It needs JDK 17+ and
the Android SDK; see `agents/flutter-app/ENVIRONMENT.md` for the dev paths.

---

# Notebooks

Execute a notebook with:

```shell
uv run jupyter nbconvert --to notebook --execute --inplace \
  notebooks/coin_classification_results.ipynb
```

Three notebooks are available:

* `coin_classification_results.ipynb` — dino-single: learning curves, correct/
  incorrect predictions, confusion matrix, and evaluation on the deterministic
  held-out test split (compares the S/B/L backbones).
* `coin_segmentation_results.ipynb` — dino-seg: the same for the per-patch model.
* `unified_data_pipeline.ipynb` — showcases the unified dataset pipeline: the
  single reader, the three on-disk formats, and the augmentation / synthetic-data
  knobs. Needs no training.

By default the results notebooks **load** the saved checkpoint (`MODE = "load"`
at the top) and its recorded history, skipping the slow re-training; set
`MODE = "train"` to train in-memory instead.

---

# More documentation

For detailed reference (model registry, dataset formats, checkpoint format, CLI
flags, the labeling tool, and the app), see the docs in `agents/`.
