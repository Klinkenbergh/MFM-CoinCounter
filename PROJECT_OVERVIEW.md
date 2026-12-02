# Euro-Coin Classification with DINOv3 — Project Overview

ToDo: Dont really need this file anymore I think? Or at least should move the information somewhere else end delete it.

A pipeline that detects/classifies **euro-coin denominations** from images using a
**DINOv3 ViT-B/16** backbone. Single-coin crops are cut out of multi-coin images,
then a small linear classification head is trained on top of the **frozen** DINOv3
backbone (linear probing). A Jupyter notebook records the training curves and shows
correct/incorrect validation predictions.

---

## 1. Task

Each single-coin crop has the YOLO label

```
<class> 0.500000 0.500000 1.000000 1.000000
```

i.e. the coin fills the whole crop (the box is trivially the entire image). So
*"detecting the type of coin"* reduces to an **8-way classification** problem: feed
the crop to DINO, take the normalized **CLS token** as the image embedding (768-d),
and put a small linear head on top.

---

## 2. Key files

| File | Purpose |
|------|---------|
| `src/coin_cntr/` | Python package: backbones, models, data, training, checkpoints, CLI. |
| `notebooks/coin_classification_results.ipynb` | Executed notebook: learning curves, correct/incorrect prediction grids, confusion matrix. |
| `PROJECT_OVERVIEW.md` | This file. |
| `pyproject.toml` | Runtime deps: `pillow`, `torch`, `torchvision`, `timm`; dev group: notebook deps. |
| `uv.lock` | Locked dependency versions. |
| `.python-version` | Python version (3.12). |

### The `coin_cntr` package

The training pipeline lives in `src/coin_cntr/`, split into focused submodules:

| Module | Purpose |
|--------|---------|
| `backbones/` | Backbone registry + factories (`dinov3-vitb16` via `timm`); uniform `Backbone` adapter. |
| `models/` | Model registry + one file per model; `build_model`; defines the `dino-single` model. |
| `data/` | Dataset registry + one file per dataset; transforms; `crop_dataset` (single-coin crop utility). |
| `training.py` | `train_one_epoch`, `validate`, `fit` (with per-epoch checkpointing). |
| `checkpoint.py` | Save / load checkpoints, find the latest one. |
| `config.py` | `TrainConfig` dataclass + default paths (`trained_dir`). |
| `cli.py` | The `coin_cntr <model> <action>` CLI + the `crop` subcommand. |

Adding a new model is easy: create a new file under `models/` that registers a
`ModelSpec` (and, if it uses a new backbone, a new backbone factory in
`backbones/`). It then shows up automatically as a CLI subcommand.

### CLI (`coin_cntr`)

The CLI uses subcommands per model:

```bash
# Train the dino-single model (linear head on frozen DINOv3).
uv run coin_cntr dino-single train --epochs 10

# Evaluate the latest saved checkpoint.
uv run coin_cntr dino-single eval

# Resume a training run from the latest checkpoint.
uv run coin_cntr dino-single train --resume
```

Trained checkpoints are saved to `models/trained/<model>/epoch-<N>.pt` by default
(override with `--out`); `eval` loads the latest epoch unless `--checkpoint` is
given.

Useful training flags:
- `--save-best` — keep only `best.pt` (best validation accuracy) instead of one
  checkpoint per epoch.
- `--save-frozen-backbone` — also include the (frozen) backbone weights in the
  checkpoint (default: the backbone is **excluded** and re-loaded from the
  weights file on load, keeping checkpoints tiny).
- `--unfreeze-backbone` — fine-tune the backbone (head at `--lr`, backbone at
  `lr * 0.1`); the backbone is then always saved.
- `--resume` — continue from the latest checkpoint in the output dir.

**`coin_cntr crop`** (cut multi-coin images into single-coin crops):

```bash
uv run coin_cntr crop --dataset datasets/euro-coins-dataset
# optional padding: --pad 0.05
```

Output goes to `<dataset>/<out>/images/<stem>_<idx>.<ext>` and
`<dataset>/<out>/labels/<stem>_<idx>.txt` (default `--out single_coin`).

---

## 3. Dataset

### Source: `datasets/euro-coins-dataset/`
- `images/` — **150** multi-coin JPG images.
- `labels/` — **150** YOLO label files (one bbox per coin in the image).
- `single_coin/` — optional generated crops (see below).

### Single-coin crops
Cut on the fly **in memory** by `SingleCoinDataset` (no cached directory
required), or written to disk by `coin_cntr crop`.

- `images/` — **336** single-coin crops (`*.jpg`).
- `labels/` — **336** single-line YOLO labels (`*.txt`), format `class cx cy w h`.
- **8 classes** (indices `0–7`) = the 8 euro-coin denominations.

### Deterministic split
The dataset is split **at the image level** in memory from a fixed seed
(`src/coin_cntr/data/split.py`): `test_split` (0.2) is held out as `test`, then
`val_split` (0.2) of the remaining pool as `val`, and the rest is `train`. Every
coin from a source image stays in the same split, so no coin leaks across
train/val/test. The single-coin and segmentation datasets share the same split.

Class distribution (per label file):

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|-------|---|---|---|---|---|---|---|---|
| Count | 41 | 51 | 56 | 32 | 50 | 27 | 51 | 28 |

> Class index → denomination: `CLASS_NAMES` in `src/coin_cntr/data/single_coin.py`
> gives `["1", "2", "5", "10", "20", "50", "100", "200"]` cents (0=1c, 1=2c, 2=5c,
> 3=10c, 4=20c, 5=50c, 6=100c/1€, 7=200c/2€). A second dataset
> (`datasets/euro-coin-detection-tfngl`, a Roboflow OBB detection export) can be
> evaluated with `coin_cntr dino-single eval --dataset <path>
> --dataset-name euro-coin-detection --split test --test`.

### `archive.zip`
The original downloaded euro-coin dataset archive (`datasets/archive.zip`).

---

## 4. Model

**DINOv3 ViT-B/16** (pretrained) — weights:
`models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (~343 MB).

- Backbone params: **85,641,216** (frozen by default).
- Linear head: `nn.Linear(768, 8)` = **6,152** trainable params.

The model architecture is provided by the well-established **`timm`** library
(version ≥ 1.0.20, which added DINOv3 support):

```python
import timm
backbone = timm.create_model("vit_base_patch16_dinov3", pretrained=False, num_classes=0)
```

`coin_cntr` only **loads the checkpoint** into that timm model (there is no
vendored model code anymore). `timm` reproduces the original Meta forward pass
almost exactly (verified: CLS-token cosine similarity ~0.99999 vs. the reference
implementation, max abs diff ~0.007).

The Meta checkpoint is mapped onto the timm model as follows:

| Meta checkpoint key | timm key |
|---------------------|----------|
| `storage_tokens` | `reg_token` |
| `blocks.N.ls1.gamma` | `blocks.N.gamma_1` |
| `blocks.N.ls2.gamma` | `blocks.N.gamma_2` |
| everything else | same name |

Dropped keys (unused at inference / zero / recomputed internally): `mask_token`,
`rope_embed.periods` (timm recomputes RoPE), and `attn.qkv.bias` / `bias_mask`
(the original QKV biases are all zero, which is why the non-`qkvb` timm variant
is used).

Architecture summary:

| Setting | Value |
|---------|-------|
| RoPE `base` | `100.0` |
| RoPE `normalize_coords` | `separate` |
| RoPE dtype | `bfloat16` |
| LayerNorm `eps` | `1e-6` |
| LayerScale init | `1e-5` |
| Normalization | ImageNet mean/std |
| Patch size | 16 |
| Embed dim | 768 |
| Depth / heads | 12 / 12 |
| Storage tokens | 4 |

`forward_features` returns `[B, 1 + 4 + HW, 768]` (CLS token + 4 register tokens +
patch tokens); the CLS token used by the linear head is index `0`.

---

## 5. Training & results

- **Split**: 208 train / 60 validation / 68 test coins (from 150 images split at
  the image level: `test_split 0.2`, `val_split 0.2`, seed 0).
- **Optimizer**: AdamW, `lr = 0.01` (backbone frozen).
- **Loss**: cross-entropy.
- **Input size**: 160 (notebook run).

Full run on the 336-crop dataset, 10 epochs (CPU):

```
epoch  1/10 | train 1.3347 0.587 | val 0.6235 0.776
epoch  2/10 | train 0.2573 0.937 | val 0.2390 0.940
epoch  3/10 | train 0.0895 0.989 | val 0.2163 0.955
epoch  4/10 | train 0.0537 1.000 | val 0.1574 0.955
epoch  5/10 | train 0.0367 1.000 | val 0.1538 0.955
epoch  6/10 | train 0.0277 1.000 | val 0.1504 0.955
epoch  7/10 | train 0.0200 1.000 | val 0.1257 0.970
epoch  8/10 | train 0.0162 1.000 | val 0.1236 0.955
epoch  9/10 | train 0.0140 1.000 | val 0.1135 0.970
epoch 10/10 | train 0.0127 1.000 | val 0.1194 0.955
```

**Validation accuracy: 64/67 = 0.955** (3 misclassified).

Small sanity run (64 samples, 2 epochs, CPU):

```
epoch 1/2 | train loss 2.5049 acc 0.212 | val loss 1.6420 acc 0.500
epoch 2/2 | train loss 0.8555 acc 0.635 | val loss 1.3104 acc 0.583
```

---

## 6. Notebook

**`notebooks/coin_classification_results.ipynb`** — a fully executed notebook that:

1. Configures paths / hyper-parameters.
2. Builds the model (frozen backbone + linear head).
3. Loads the dataset and splits train/val.
4. Trains (linear probing) and records per-epoch loss & accuracy.
5. Plots learning curves.
6. Shows a grid of correct validation predictions (green).
7. Shows a grid of incorrect predictions (red).
8. Shows a confusion matrix.

All 19 cells ran with **no errors**; **4 figures** are embedded. The notebook
resolves `datasets/` and `models/` relative to the repo root from the installed
`coin_cntr` package, so it runs correctly no matter which directory it is
launched from (e.g. `notebooks/`).

```bash
# View in a browser
uv run jupyter notebook notebooks/coin_classification_results.ipynb

# Re-run it fresh (re-trains and regenerates figures)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/coin_classification_results.ipynb
```

---

## 7. Environment & dependencies

- Managed with **uv** (Python 3.12).
- Runtime deps (in `pyproject.toml`): `pillow`, `torch`, `torchvision`, `timm`.
- The package is installed as `coin_cntr` and exposes a `coin_cntr` console
  script (the CLI).

Notebook deps are declared in the `dev` dependency group (also in
`pyproject.toml`), so `uv run` / `uv sync` installs them automatically:
`ipykernel`, `matplotlib`, `nbconvert`, `nbformat`.

```bash
uv sync   # installs runtime + dev deps
```

> Note: packages installed ad-hoc with `uv pip install` are pruned whenever `uv run`
> re-syncs the environment, so declare any extra deps in `pyproject.toml` instead.

If the venv is recreated, reinstall them with the command above.

> Note: the `.venv` python symlink once pointed at a missing interpreter; running
> `uv run` rebuilds the env (downloads CPython 3.12 and reinstalls deps).

---

## 8. Repo status

- The repo has **no commits yet** (fresh `main` branch); all files are untracked.
- `.gitignore` ignores the virtualenv / caches / dataset archives as appropriate.
