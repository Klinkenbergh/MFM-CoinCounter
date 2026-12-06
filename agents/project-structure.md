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
│   ├── euro-coin-detection-tfngl/  # Roboflow OBB detection dataset (train/ valid/ test/).
│   ├── custom-coin-ds/       # Custom euro-coin dataset (raw-images/ labels/), built by dataset-app.
│   └── backgrounds/          # Table-background images for synthetic data.
├── models/                   # Pretrained + trained weights (git-ignored).
│   ├── dinov3_src/           # DINOv3 pretrained checkpoint.
│   └── trained/<NAME>/       # Trained model checkpoints (written by the CLI).
├── notebooks/                # Jupyter notebooks.
│   └── coin_classification_results.ipynb  # Executed notebook (results/figures).
├── scripts/                  # Helper scripts (e.g. export_onnx.py for the Flutter app).
├── flutter-app/              # Android app: on-device single-coin classifier (own Flutter project).
├── dataset-app/              # Coin-labeling web tool (own uv project; see agents/dataset-app.md).
├── pyproject.toml            # Project metadata, deps, console script.
├── uv.lock                   # Locked dependency versions.
└── README.md
```

The two companion apps are **independent of `src/coin_cntr/`** (they have their
own projects/deps) and are documented separately:

- **`flutter-app/`** — Android app that runs the `dino-single` classifier
  on-device via ONNX Runtime. See [`agents/flutter-app/app.md`](flutter-app/app.md)
  (built app) and `agents/flutter-app/ENVIRONMENT.md` / `SANDBOX_SETUP.md`.
- **`dataset-app/`** — labeling tool that builds `datasets/custom-coin-ds/`
  from raw photos. See [`agents/dataset-app.md`](dataset-app.md).

## The `coin_cntr` package

```
src/coin_cntr/
├── __init__.py          # Re-exports the public API; `main()`.
├── cli.py               # `coin_cntr <model> <action>` CLI + the `crop` subcommand.
├── training.py          # `train_one_epoch`, `validate`, `fit` (checkpointing loop).
├── checkpoint.py        # Save/load checkpoints, `latest_checkpoint`, `apply_checkpoint`.
├── metadata.py          # `build_training_metadata` (rich `training_meta` stored in checkpoints).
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
    ├── annotations.py   # Shared data model (`ImageRecord`, `CoinAnnotation`) + `CLASS_NAMES`.
    ├── reader.py        # `read_image_records` (normalize any format into records).
    ├── unified.py       # `UnifiedCoinDataset` (one code path; classification + segmentation).
    ├── augment.py       # `AugmentationConfig` (rotation / color / context crop).
    ├── synthetic.py     # `SyntheticConfig` + `SyntheticGenerator` (on-the-fly synthetic images).
    ├── transforms.py    # ImageNet mean/std + `build_transforms` + `SegmentationTransform`.
    ├── crop.py          # `crop_dataset` (cut multi-coin YOLO into single-coin crops).
    ├── split.py         # Deterministic image-level train/val/test split (`image_stems`, `partition_stems`).
    ├── single_coin.py   # `SingleCoinDataset` (delegates to `UnifiedCoinDataset`).
    ├── raw_multi_coin.py  # `RawMultiCoinSegmentationDataset` (delegates to `UnifiedCoinDataset`).
    ├── euro_coin_detection.py  # `EuroCoinDetectionDataset` (Roboflow OBB detection splits).
    └── multi_coin.py    # `MultiCoinSegmentationDataset` (delegates to `UnifiedCoinDataset`).
```

### Module responsibilities

| Module | Responsibility |
|--------|----------------|
| `cli.py` | Parses `coin_cntr <model> <action> [opts]` and the `crop` subcommand; builds configs/models, runs train/eval. |
| `models/` | Model registry + one file per model; `build_model` constructs a model from a `ModelSpec`. |
| `data/` | Reader + unified dataset (one code path); the legacy per-format datasets delegate to it; transforms; crop; augmentation; synthetic images. |
| `training.py` | Per-epoch train/validate loops and `fit`, which also writes checkpoints. |
| `checkpoint.py` | Serializes/deserializes checkpoints; picks the default checkpoint to load. |
| `metadata.py` | Builds the rich `training_meta` dict stored in every checkpoint (all training params + run-time facts). |
| `config.py` | `TrainConfig` (hyper-params) + helpers for default dataset/weights/output paths. |
| `backbones/` | Uniform backbone interface + registry (currently DINOv3 via `timm`). |

### Data flow (training)

1. `cli.py` parses args → builds a `TrainConfig` (dataset roots, augmentation,
   synthetic config).
2. `build_model(model_name, config, device)` → backbone (from `backbones/`) wrapped
   in a `Backbone` adapter, plus a `CoinClassifier` head.
3. `data.read_image_records` normalizes the dataset root(s) → `ImageRecord`s;
   `UnifiedCoinDataset` assigns the split and applies augmentation / synthetic
   images; `_make_train_val_loaders` builds train/val DataLoaders.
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
