# CLI reference

The CLI is `coin_cntr` (installed as a console script). Use it via `uv run
coin_cntr`. Subcommands are generated from the **model registry** — one model
subcommand per registered model, each with `train` and `eval` actions — plus a
top-level `crop` subcommand.

```
coin_cntr <model> <action> [options]
coin_cntr crop [options]
```

## Generic help

```bash
uv run coin_cntr --help                 # list models + crop
uv run coin_cntr dino-single --help     # list actions
uv run coin_cntr dino-single train --help   # list train options
uv run coin_cntr dino-single eval --help    # list eval options
uv run coin_cntr crop --help            # list crop options
```

## Actions

### `train`

Fit a model and write checkpoints.

```bash
uv run coin_cntr dino-single train \
  --epochs 10 --img-size 160 --batch-size 16 --lr 0.01

# Segmentation model (full multi-coin images, per-patch labels). Defaults to the
# raw euro-coins-dataset with the same deterministic image-level split as
# dino-single, so both models see the same train/val/test images.
uv run coin_cntr dino-seg train \
  --epochs 10 --img-size 160 --batch-size 16 --lr 0.01

# ...or train on a Roboflow OBB split (which has its own train/valid/test folders)
uv run coin_cntr dino-seg train \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-segmentation --split train

# ...or combine several datasets into one training set, with augmentation and
# on-the-fly synthetic images
uv run coin_cntr dino-single train \
  --dataset datasets/euro-coins-dataset,datasets/custom-coin-ds \
  --dataset datasets/euro-coin-detection-tfngl \
  --synthetic --synthetic-prob 0.3
```

Options:

| Option | Default | Description |
|--------|---------|-------------|
| `--dataset PATH[,PATH...]` | `datasets/euro-coins-dataset` | Dataset root(s). Repeatable and/or comma-separated; several roots are combined into one unified dataset (any mix of formats). |
| `--dataset-name NAME` | task default | Dataset kind from the registry. Defaults to `unified-single` for classification and `unified-segmentation` for segmentation (also `single-coin`, `euro-coin-detection`, `euro-coin-segmentation`, `euro-coin-raw-segmentation`). |
| `--split NAME` | — | Split to read for datasets with `train/`/`valid/`/`test/` (e.g. `test`). |
| `--backbone NAME` | model default | Backbone variant (`dinov3-vits16`, `dinov3-vitb16`, `dinov3-vitl16`). If set, `--out` defaults to `models/trained/<model>-<backbone>`. |
| `--weights PATH` | `models/dinov3_src/...vitb16...pth` | Backbone weights. With `--backbone`, defaults to that variant's `model.safetensors`. |
| `--img-size N` | `224` | Input resolution (the minimum resolution when `--dynamic-img-size` is set). Images are resized preserving their aspect ratio and edge-padded to a square. |
| `--max-img-size N` | `512` | Upper cap for the per-batch resolution with `--dynamic-img-size`, and the fixed resolution used for validation/eval. |
| `--dynamic-img-size` | off | Sample a random input resolution per batch during training (between `--img-size` and `--max-img-size`, multiples of 16) so the model sees several scales. Train-only; validation/eval use `--max-img-size`. |
| `--max-source-size N` | `1000` | Downscale source images whose longest side exceeds this (pixels) before cropping/augmenting (`0` disables). Keeps huge images (e.g. 4000×3000) from bottlenecking the CPU pipeline. |
| `--batch-size N` | `16` | Batch size. |
| `--num-workers N` | auto (`min(8, cpus-2)`) | DataLoader worker processes for parallel data/synthetic generation. `0` disables multiprocessing. Use several when training with synthetic images — the CPU data pipeline (not the GPU) is often the bottleneck. |
| `--epochs N` | `1` | Number of epochs (for `--resume`, the checkpoint's plan). |
| `--lr X` | `1e-3` | Learning rate (head). |
| `--val-split X` | `0.2` | Validation fraction (of the non-test pool, at the image level). |
| `--test-split X` | `0.2` | Test fraction held out from the raw dataset (at the image level, before single-coin cropping). |
| `--limit N` | — | Cap samples (quick tests). |
| `--unfreeze-backbone` | off | Also train the backbone at `lr * 0.1`. |
| `--seed N` | `0` | Random seed. |
| `--save-frozen-backbone` | off | Include the frozen backbone in checkpoints. |
| `--save-best` | off | Save only `best.pt` instead of one per epoch. |
| `--resume` | off | Continue from the latest checkpoint. |
| `--out DIR` | `models/trained/<model>` | Checkpoint directory. |
| `--device auto/cpu/cuda/mps` | `auto` | Device. |

Data-augmentation options (unified datasets only; on by default):

| Option | Default | Description |
|--------|---------|-------------|
| `--no-aug` | off | Disable data augmentation. |
| `--no-context-crop` | off | Use the tight bounding-box crop instead of a context crop (single-coin). |
| `--aug-rotation-prob X` | `0.5` | Probability of 90° rotation. |
| `--aug-color-prob X` | `0.5` | Probability of color jitter. |
| `--aug-brightness X` | `0.2` | Brightness jitter half-range. |
| `--aug-contrast X` | `0.2` | Contrast jitter half-range. |
| `--aug-saturation X` | `0.2` | Saturation jitter half-range. |
| `--aug-hue X` | `0.05` | Hue jitter half-range. |
| `--aug-context-scale-min X` | `1.5` | Context-crop side multiplier, min. |
| `--aug-context-scale-max X` | `3.0` | Context-crop side multiplier, max. |

Synthetic-image options (unified datasets only; off by default):

| Option | Default | Description |
|--------|---------|-------------|
| `--synthetic` | off | Enable on-the-fly synthetic coin-on-table images. |
| `--no-synthetic` | off | Disable synthetic images (overrides a resumed config). |
| `--synthetic-prob X` | `0.3` | Fraction of samples **replaced** by synthetic ones (legacy replace mode). |
| `--synthetic-ratio X` | off | Synthetic samples **added** per real sample each epoch (expands the epoch; takes precedence over `--synthetic-prob`). |
| `--synthetic-coins N` | `4` | Max coins per synthetic multi-coin image. |
| `--synthetic-scale-min X` | `0.12` | Synthetic coin side as fraction of background, min. |
| `--synthetic-scale-max X` | `0.25` | Synthetic coin side as fraction of background, max. |
| `--synthetic-single-fill-min X` | `0.30` | Single-coin synthetic: coin fill fraction of frame, min. |
| `--synthetic-single-fill-max X` | `0.50` | Single-coin synthetic: coin fill fraction of frame, max. |
| `--synthetic-multi-margin X` | `0.25` | Multi-coin synthetic: background margin around the coins (fraction of bbox). |
| `--synthetic-backgrounds DIR` | `datasets/backgrounds` | Background (table) image directory. |
| `--synthetic-background-size N` | `1024` | Max dimension of loaded background images; high-res tables are downsampled in memory and the raw buffer is released (0 disables). |

> **Two ways to mix synthetic images.** `--synthetic-prob` *replaces* a fraction of
> each epoch with synthetic samples (the epoch stays the same size). `--synthetic-ratio`
> *expands* the epoch: it appends `ratio` fresh synthetic samples per real sample, so
> every real sample is still seen each epoch. For a small real dataset, `--synthetic-ratio`
> (e.g. `5` for 5× synthetic) is usually the better choice. Both require `--synthetic`.
> Validation is always clean real data (no augmentation or synthetic samples).

### `eval`

Load a checkpoint and report validation metrics.

```bash
uv run coin_cntr dino-single eval
```

Options: same common options as `train` (`--dataset`, `--dataset-name`,
`--split`, `--img-size`, `--batch-size`, `--limit`, `--device`, `--out`), plus:

| Option | Default | Description |
|--------|---------|-------------|
| `--checkpoint PATH` | latest in `--out` | Specific checkpoint to load. |
| `--test` | off | Evaluate the held-out **test** split. For raw datasets this is the deterministic image-level `test` split; for folder-based datasets it evaluates the whole selected split. |

## Examples

```bash
# Quick smoke test (tiny dataset, 1 epoch)
uv run coin_cntr dino-single train --limit 24 --epochs 1 --img-size 128

# Full linear-probing run, keep only the best checkpoint
uv run coin_cntr dino-single train --epochs 10 --save-best

# Train the same single-coin classifier on a different backbone size
# (weights default to that variant's HuggingFace safetensors; checkpoints go to
# models/trained/dino-single-dinov3-vitl16 by default)
uv run coin_cntr dino-single train --backbone dinov3-vitl16 --epochs 10 --save-best

# Evaluate the latest checkpoint on the deterministic validation split
uv run coin_cntr dino-single eval

# Evaluate on the deterministic held-out test split (image level, seed 0)
uv run coin_cntr dino-single eval --test

# Evaluate on a held-out Roboflow OBB test split (no train/val split)
uv run coin_cntr dino-single eval \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-detection \
  --split test --test

# Resume a run and extend it to 20 epochs
uv run coin_cntr dino-single train --epochs 20 --resume

# Cut a multi-coin dataset into single-coin crops (into <dataset>/single_coin)
uv run coin_cntr crop --dataset datasets/euro-coins-dataset
```

## `crop`

Cut every coin in a multi-coin YOLO dataset into its own image + single-line
label (used to build the single-coin dataset).

```bash
uv run coin_cntr crop --dataset datasets/euro-coins-dataset --out single_coin --pad 0.05
```

| Option | Default | Description |
|--------|---------|-------------|
| `--dataset PATH` | `datasets/euro-coins-dataset` | Multi-coin dataset dir (with `images/`/`labels/`). |
| `--out PATH` | `single_coin` | Output subdir (inside the dataset dir, or an absolute path). |
| `--pad X` | `0` | Padding around each box as a fraction of box size. |
| `--min-size N` | `1` | Skip crops below this pixel size. |
| `--overwrite` | off | Overwrite existing crops instead of skipping them. |

## Adding a subcommand

Model subcommands are auto-generated from `src/coin_cntr/models/` (the model
registry). Register a new `ModelSpec` and a new `coin_cntr <name>` subcommand
appears automatically; no CLI code changes are needed.
