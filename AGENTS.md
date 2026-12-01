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
- **Models:** one file each under `src/coin_cntr/models/` (currently `single_coin.py` → `dino-single`).
- **Backbones:** defined in `src/coin_cntr/backbones/` (currently `dinov3-vitb16`).
- **Datasets:** one file each under `src/coin_cntr/data/` (currently `single_coin.py`), plus the crop utility `data/crop.py`.

## Reading this repo efficiently

You don't need to read everything. Start with the files in **`agents/`**, which
document the parts of the system in detail:

| File | What it covers |
|------|----------------|
| `agents/project-structure.md` | Full layout, module responsibilities, data flow, environment. |
| `agents/models.md` | How models are defined/registered and how to add new ones. |
| `agents/backbones.md` | How backbones are defined/registered and how to add new ones. |
| `agents/datasets.md` | Dataset layout & conventions (single-coin, multi-coin, future datasets). |
| `agents/checkpoints.md` | Checkpoint format, saving/loading, and CLI flags. |
| `agents/cli.md` | Full CLI reference. |

Read only the file(s) relevant to the model/task you're working on.
