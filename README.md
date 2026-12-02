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
This is currently only used as a test dataset, cause the previous dataset is small and reaches high accuracy. This
dataset has a proper test/train/val split (for the previous one, we made our own on the fly but that's not the
proper way to do it).

# Usage
The package ships a `coin_cntr` CLI (run through `uv`). Here are a few common commands:

```shell
# Cut the raw multi-coin dataset into single-coin crops
uv run coin_cntr crop --dataset datasets/euro-coins-dataset

# Train the dino-single model (linear probing on a frozen DINOv3 backbone)
uv run coin_cntr dino-single train --epochs 10

# Keep only the best checkpoint instead of one per epoch
uv run coin_cntr dino-single train --epochs 10 --save-best

# Evaluate the latest checkpoint
uv run coin_cntr dino-single eval

# Evaluate on the held-out Roboflow test split (a different dataset)
uv run coin_cntr dino-single eval \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-detection \
  --split test --test

# List all models/subcommands
uv run coin_cntr --help
```

Useful flags: `--dataset-name` selects the dataset kind from the registry
(`single-coin` or `euro-coin-detection`), `--split` picks a `train`/`valid`/`test`
directory, and `--test` evaluates the whole dataset as a test set (no train/val
split). Checkpoints store the per-epoch training/validation history, so the
learning curves can be re-drawn on load without re-training.

To execute the notebook, run
```shell
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/coin_classification_results.ipynb
```
By default the notebook **loads** the saved checkpoint (`MODE = "load"` at the top)
and its recorded history, skipping the slow re-training; set `MODE = "train"` to
train in-memory instead. It plots the learning curves, the validation
correct/incorrect predictions and confusion matrix, and finally evaluates the
model on the held-out Roboflow test split.

