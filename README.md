CoinCollector Prototype
=======================

Just a prototype, majority of code AI generated.

Contains boilerplate to load a dataset, convert it into a single-coin dataset and then train a 2 layer FCNN classifier
on it.

# Setup
To get started, you need to download the dataset and the DinoV3 checkpoint.

For the dataset, download it from hugging face: https://www.kaggle.com/datasets/janstaffa/euro-coins-dataset

Extract it into `datasets/euro-coins-dataset` (i.e. that dir should have an `images` and `labels` subdir from the
archive).

For dino, we use https://huggingface.co/Shio-Koube/Dinov3-reupload/tree/main

Download the vitb16_pretrain checkpoint to this path: `models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`.

Optionally, a second dataset `datasets/euro-coin-detection-tfngl` from https://universe.roboflow.com/euro-currency/euro-coin-detection-tfngl
(this dir should contain `test`, `train` and `valid` subdirs; Pick YoloV5 OBB as type).
This is an additional held-out dataset. The `euro-coins-dataset` now has a
proper **deterministic, image-level** train/val/test split (computed in-memory
from a fixed seed, so two coins from the same image never land in different
splits) — see `src/coin_cntr/data/split.py`.

# Usage
The package ships a `coin_cntr` CLI (run through `uv`). Here are a few common commands:

```shell
# Train the dino-single model (linear probing on a frozen DINOv3 backbone).
# Defaults to the raw euro-coins-dataset; single-coin crops are cut on the fly
# in memory and split deterministically at the image level.
uv run coin_cntr dino-single train --epochs 10

# Keep only the best checkpoint instead of one per epoch
uv run coin_cntr dino-single train --epochs 10 --save-best

# Evaluate the latest checkpoint on the deterministic validation split
uv run coin_cntr dino-single eval

# Evaluate on the deterministic held-out test split (image level, seed 0)
uv run coin_cntr dino-single eval --test

# Evaluate on the held-out Roboflow test split (a different dataset)
uv run coin_cntr dino-single eval \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-detection \
  --split test --test

# List all models/subcommands
uv run coin_cntr --help
```

Useful flags: `--dataset-name` selects the dataset kind from the registry
(`single-coin` for classification, `euro-coin-raw-segmentation` for
segmentation, `euro-coin-detection`/`euro-coin-segmentation` for the Roboflow
splits), `--split` picks a `train`/`valid`/`test` directory, `--test-split`/`
--val-split` set the deterministic image-level split fractions, and `--test`
evaluates the held-out test split. Checkpoints store the per-epoch
training/validation history, so the learning curves can be re-drawn on load
without re-training.

To execute the notebook, run
```shell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/coin_classification_results.ipynb
```
By default the notebook **loads** the saved checkpoint (`MODE = "load"` at the top)
and its recorded history, skipping the slow re-training; set `MODE = "train"` to
train in-memory instead. It plots the learning curves, the validation
correct/incorrect predictions and confusion matrix, and finally evaluates the
model on the held-out Roboflow test split.

