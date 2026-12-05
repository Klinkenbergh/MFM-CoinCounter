# AGENTS.md

This repository trains machine-learning models to **detect and classify euro
coins** from images. A vision backbone (currently DINOv3) is combined with a
small classification head, and checkpoints are stored on disk.

## Environment

- Python 3.12, managed with **uv** (`uv run`, `uv sync`).
- Core deps: `torch`, `torchvision`, `timm`, `pillow` (see `pyproject.toml`).
- The train/eval code is a package at `src/coin_cntr/` with a `coin_cntr` CLI.
- Datasets live in `datasets/`, pretrained weights in `models/` (both git-ignored).

## Quick orientation

- **Run the CLI:** `uv run coin_cntr <model> <action> ...` (e.g. `uv run coin_cntr dino-single train --epochs 10`), plus `uv run coin_cntr crop ...` to cut a multi-coin dataset into single-coin crops.
- **Code entry point:** `src/coin_cntr/` (package); the CLI is `src/coin_cntr/cli.py`.
- **Models:** one file each under `src/coin_cntr/models/` (currently `single_coin.py` → `dino-single`, `segmentation.py` → `dino-seg`).
- **Backbones:** defined in `src/coin_cntr/backbones/` (`dinov3-vits16|vitb16|vitl16`).
- **Datasets:** a **unified pipeline** normalizes every format via `data/reader.py` and reads them through `UnifiedCoinDataset` (`data/unified.py`); the per-format datasets are thin wrappers. See `agents/datasets.md`.
- **Companion apps (independent of `src/coin_cntr/`):** `flutter-app/` (on-device Android classifier) and `dataset-app/` (coin-labeling web tool) — see `agents/flutter-app/app.md` and `agents/dataset-app.md`.

## Reading this repo efficiently

You don't need to read everything. Start with the files in **`agents/`**, which
document the parts of the system in detail:

| File | What it covers |
|------|----------------|
| `agents/project-structure.md` | Full layout, module responsibilities, data flow, environment. |
| `agents/models.md` | How models are defined/registered and how to add new ones. |
| `agents/backbones.md` | How backbones are defined/registered and how to add new ones. |
| `agents/datasets.md` | Dataset layout & the unified dataset pipeline (`data/reader.py` → `UnifiedCoinDataset`), formats, augmentation & synthetic images. |
| `agents/checkpoints.md` | Checkpoint format, saving/loading, and CLI flags. |
| `agents/cli.md` | Full CLI reference. |
| `agents/dataset-app.md` | The coin-labeling web tool (`dataset-app/`) — detect, classify, scene correspondence, export. |
| `agents/flutter-app/app.md` | The Android on-device classifier (`flutter-app/`) — model, ONNX export, architecture, build/test. |

Read only the file(s) relevant to the model/task you're working on.
