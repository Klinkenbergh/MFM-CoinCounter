# Project structure

This file describes the layout of the repository and how the pieces fit
together. Read it if you need to understand the whole pipeline; if you're
working on a specific model, `models.md`, `backbones.md` and `datasets.md` are
usually enough.

## Top-level layout

```
.
├── AGENTS.md                 # This project's agent instructions (start here).
├── agents/                   # Detailed documentation (this directory).
├── src/coin_cntr/            # The Python package (all train/eval code).
├── datasets/                 # Datasets (git-ignored).
│   ├── euro-coins-dataset/   # Euro-coin dataset (images/ labels/ archive.zip).
│   └── euro-coin-detection-tfngl/  # Roboflow OBB detection dataset (train/ valid/ test/).
├── models/                   # Pretrained + trained weights (git-ignored).
│   ├── dinov3_src/           # DINOv3 pretrained checkpoint.
│   └── trained/<NAME>/       # Trained model checkpoints (written by the CLI).
├── notebooks/                # Jupyter notebooks.
│   └── coin_classification_results.ipynb  # Executed notebook (results/figures).
├── pyproject.toml            # Project metadata, deps, console script.
├── uv.lock                   # Locked dependency versions.
├── README.md
└── PROJECT_OVERVIEW.md       # Human-readable project overview.
```

## The `coin_cntr` package

```
src/coin_cntr/
├── __init__.py          # Re-exports the public API; `main()`.
├── cli.py               # `coin_cntr <model> <action>` CLI + the `crop` subcommand.
├── training.py          # `train_one_epoch`, `validate`, `fit` (checkpointing loop).
├── checkpoint.py        # Save/load checkpoints, `latest_checkpoint`, `apply_checkpoint`.
├── config.py            # `TrainConfig` dataclass, default paths, `trained_dir()`.
├── backbones/
│   ├── __init__.py      # Backbone registry + `build_backbone`.
│   ├── base.py          # `Backbone` adapter (uniform `embed`/`forward_features`).
│   └── dinov3.py        # DINOv3 (S/B/L) via `timm` + safetensors/Meta loaders.
├── models/
│   ├── __init__.py      # Model registry; imports model modules so they self-register.
│   ├── base.py          # `ModelSpec`, `CoinClassifier`, `build_model`.
│   └── single_coin.py   # The `dino-single` model (one file per model).
└── data/
    ├── __init__.py      # Dataset registry + `build_dataset`; re-exports transforms/crop.
    ├── transforms.py    # ImageNet mean/std + `build_transforms`.
    ├── crop.py          # `crop_dataset` (cut multi-coin YOLO into single-coin crops).
    ├── split.py         # Deterministic image-level train/val/test split (`image_stems`, `partition_stems`).
    ├── single_coin.py   # `SingleCoinDataset` (crops on the fly in memory) + `CLASS_NAMES`.
    └── euro_coin_detection.py  # `EuroCoinDetectionDataset` (Roboflow OBB detection splits).
```

### Module responsibilities

| Module | Responsibility |
|--------|----------------|
| `cli.py` | Parses `coin_cntr <model> <action> [opts]` and the `crop` subcommand; builds configs/models, runs train/eval. |
| `models/` | Model registry + one file per model; `build_model` constructs a model from a `ModelSpec`. |
| `data/` | Dataset registry + one file per dataset; transforms; the `crop_dataset` utility. |
| `training.py` | Per-epoch train/validate loops and `fit`, which also writes checkpoints. |
| `checkpoint.py` | Serializes/deserializes checkpoints; picks the default checkpoint to load. |
| `config.py` | `TrainConfig` (hyper-params) + helpers for default dataset/weights/output paths. |
| `backbones/` | Uniform backbone interface + registry (currently DINOv3 via `timm`). |

### Data flow (training)

1. `cli.py` parses args → builds a `TrainConfig`.
2. `build_model(model_name, config, device)` → backbone (from `backbones/`) wrapped
   in a `Backbone` adapter, plus a `CoinClassifier` head.
3. `data.SingleCoinDataset` loads (or crops on demand) single-coin crops;
   `_make_loaders` splits train/val.
4. `training.fit` runs `train_one_epoch`/`validate` and writes a checkpoint per
   epoch (or `best.pt` with `--save-best`).

## Environment & dependencies

- **Python 3.12** (`.python-version`), managed with **uv**.
- Runtime deps in `pyproject.toml`: `pillow`, `torch`, `torchvision`, `timm`.
- Notebook deps in the `dev` group: `ipykernel`, `matplotlib`, `nbconvert`, `nbformat`.
- The `coin_cntr` console script is registered in `pyproject.toml`
  (`[project.scripts] coin_cntr = "coin_cntr.cli:main"`).

```bash
uv sync                  # install runtime + dev deps
uv run coin_cntr --help  # check the CLI is wired up
```

> Note: any extra dependency must be added to `pyproject.toml`, not installed
> ad-hoc — `uv run` re-syncs and prunes ad-hoc packages.

## Conventions

- Paths to datasets/weights are passed explicitly or defaulted in `config.py`.
- Trained checkpoints go to `models/trained/<model>/` by default.
- Model and backbone names are the keys in their registries; the CLI subcommands
  are generated from the model registry automatically.
