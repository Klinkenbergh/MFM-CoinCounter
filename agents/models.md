# Models

A **model** is a backbone + a small head (a linear classifier for
classification, or a patch-classification head for segmentation). Each model
lives in **its own file** under `src/coin_cntr/models/` and registers itself by
name in the model registry (`src/coin_cntr/models/base.py`). The CLI generates
one subcommand per registered model.

## How a model is defined

A model is a `ModelSpec` (frozen dataclass) registered by name:

```python
# models/base.py
@dataclass(frozen=True)
class ModelSpec:
    name: str          # CLI subcommand / output-dir name, e.g. "dino-single"
    description: str   # short help text
    backbone: str      # key into the backbone registry, e.g. "dinov3-vitb16"
    num_classes: int   # number of output classes
    task: str = "classification"  # "classification" or "segmentation"
    build: callable | None  # optional (config, device) -> nn.Module factory
```

The `task` field drives the loss/metric the training loop uses and the transform
the CLI builds for the dataset. `"classification"` uses a `CrossEntropyLoss` on
`[B, C]` logits and reports accuracy; `"segmentation"` uses a `CrossEntropyLoss`
on `[B, C, H, W]` per-patch logits and reports mean IoU.

Each model module calls `register_model(...)` at import time, e.g.
`src/coin_cntr/models/single_coin.py`:

```python
from coin_cntr.models.base import ModelSpec, register_model

register_model(ModelSpec(
    name="dino-single",
    description="Linear head on top of a frozen DINOv3 ViT-B/16 (single-coin crops).",
    backbone="dinov3-vitb16",
    num_classes=8,
))
```

`build_model(name, config, device)` looks the spec up. If the spec provides a
custom `build`, it is used; otherwise the backbone is built via
`build_backbone(spec.backbone, config.weights, device)` and wrapped in a
`CoinClassifier`. If `config.unfreeze_backbone` is set, the backbone params are
made trainable; otherwise they are frozen (linear probing).

## Current models

### `dino-single` (in `src/coin_cntr/models/single_coin.py`)

- **Backbone:** `dinov3-vitb16` by default (DINOv3 ViT-B/16 via `timm`, see
  `backbones.md`). The size can be overridden with `--backbone
  dinov3-vits16|dinov3-vitb16|dinov3-vitl16`; the head adapts automatically
  because it is built from `backbone.embed_dim`.
- **Head:** `nn.Linear(embed_dim, 8)` — `embed_dim` is 384/768/1024 for the
  small/base/large backbones.
- **Task:** 8-way classification of a single-coin crop. Each crop's YOLO label is
  `class 0.5 0.5 1.0 1.0` (the coin fills the crop), so "detecting the type"
  reduces to classification on the CLS token.
- **Result (linear probing, 10 epochs, base, deterministic image-level split
  `seed=0`, `test_split 0.2`, `val_split 0.2`):** val acc 0.917 (55/60); test acc
  0.956 (65/68).

### `dino-seg` (in `src/coin_cntr/models/segmentation.py`)

- **Backbone:** `dinov3-vitb16` (frozen, same as `dino-single`).
- **Head:** a small patch-classification head (`Conv2d(768, 256)` → `BatchNorm2d`
  → `ReLU` → `Conv2d(256, 9)`), applied to the **patch tokens** of the ViT.
- **Task:** `"segmentation"` — patch-level classification of a full (possibly
  multi-coin) image. DINOv3 emits one token per `16x16` patch; the model reshapes
  the patch tokens back into a `[768, grid, grid]` feature map (dropping the CLS
  and register tokens) and classifies every patch independently. It outputs
  `num_classes + 1 = 9` channels: `0` = background, `1..8` = denominations.
- **Dataset:** `euro-coin-segmentation` (see `datasets.md`). The target is a
  `[grid, grid]` integer label map produced by
  `SegmentationTransform`/`build_segmentation_transforms`.

## Adding a new model

1. If it needs a new backbone, register one first (see `backbones.md`).
2. Create a new file `src/coin_cntr/models/<name>.py` and call `register_model(...)`
   with a `ModelSpec`. If the model needs a custom architecture, set `build` to a
   `(config, device) -> nn.Module` factory instead of relying on `CoinClassifier`.
3. That's it — the model appears as `coin_cntr <name> train|eval` automatically
   (no CLI changes needed).

### Notes for future models

- The package is designed to grow beyond single-coin classification (e.g.
  **multi-coin detection**, other coin datasets). A future model may need a
  different head (e.g. a detection head) and a different dataset loader. Add
  those as new modules and reference them from the model's spec.
- If a model needs a non-CLS-token image representation, add a `Backbone`
  subclass (see `backbones.md`) or a custom model class in its file.
- Keep `num_classes` consistent with the dataset's class count (see
  `datasets.md` for how class indices map to denominations).
