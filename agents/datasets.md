# Datasets

Datasets live under `datasets/` (git-ignored). The training pipeline reads them
through a single code path:

* **`data/reader.py`** — `read_image_records` normalizes any supported on-disk
  format into a list of `ImageRecord`s.
* **`data/unified.py`** — `UnifiedCoinDataset` consumes those records and yields
  samples for either task (classification or segmentation). It accepts **one or
  more** dataset roots (any mix of formats), assigns each image a split, and
  applies optional augmentation / synthetic images.
* **`data/annotations.py`** — the shared in-memory data model (`ImageRecord`,
  `CoinAnnotation`, `DatasetInfo`) plus the canonical `CLASS_NAMES` /
  `DENOM_TO_INDEX`.

The legacy per-format datasets (`single-coin`, `euro-coin-detection`,
`euro-coin-segmentation`, `euro-coin-raw-segmentation`) are kept as thin
wrappers over `UnifiedCoinDataset`, so there is one code path. They are
registered by name in `src/coin_cntr/data/__init__.py`:

* **single-coin** (`data/single_coin.py`) — single-coin crops (`images/` +
  `labels/`, one coin per image). This is what the `dino-single` classifier is
  trained on.
* **euro-coin-detection** (`data/euro_coin_detection.py`) — a Roboflow
  YOLOv5-OBB detection dataset with `train/`/`valid/`/`test/` splits
  (`images/` + `labelTxt/`), each coin annotated as an oriented box. Useful for
  evaluating the single-coin classifier on held-out data.
* **euro-coin-segmentation** (`data/multi_coin.py`) — the same Roboflow
  YOLOv5-OBB splits, but read as **full images** (several coins per image) with a
  per-patch label map. This is what the `dino-seg` segmentation model is trained
  on.
* **euro-coin-raw-segmentation** (`data/raw_multi_coin.py`) — like
  `euro-coin-segmentation`, but reads a **raw multi-coin dataset** (plain YOLO
  boxes in `images/` + `labels/`, **no** `train/`/`valid/`/`test/` split folders)
  such as the original `euro-coins-dataset`.

The **unified** datasets (the CLI defaults) are:
* **unified-single** (`data/unified.py`, `UnifiedSingleCoinDataset`) —
  classification, one crop per coin, with augmentation / synthetic support.
* **unified-segmentation** (`data/unified.py`, `UnifiedSegmentationDataset`) —
  segmentation, full image + per-patch label map, with augmentation / synthetic
  support.

`data/crop.py` cuts a raw multi-coin YOLO dataset into single-coin crops.

## Layout

```
datasets/euro-coins-dataset/
├── archive.zip          # original downloaded dataset archive
├── images/              # 150 multi-coin JPG images
└── labels/              # 150 YOLO label files (one bbox per coin per image)
```

The `single_coin/` crop directory is **optional** (created only by `coin_cntr
crop`). By default the single-coin dataset crops the raw images **on the fly, in
memory** (see [`SingleCoinDataset`](#singlecoindataset)), so it does not need to
exist.

## Label format (YOLO)

Each label file is one line per object:

```
<class> <cx> <cy> <w> <h>
```

- `class`: integer index (0-based).
- `cx, cy, w, h`: normalized (0–1) box center and size.

### Single-coin crops

Each single-coin crop has exactly one coin, and its label is always

```
<class> 0.500000 0.500000 1.000000 1.000000
```

i.e. the object fills the whole crop. So **detecting the coin type reduces to
8-way classification** on the crop (the CLS token of the backbone).

## Classes

The single-coin dataset has **8 classes** (indices `0–7`), the 8 euro-coin
denominations. Distribution per class:

| Class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|-------|---|---|---|---|---|---|---|---|
| Count | 41 | 51 | 56 | 32 | 50 | 27 | 51 | 28 |

> **Class names:** `CLASS_NAMES` (defined in `data/annotations.py`, re-exported
> from `coin_cntr.data`) maps class index → denomination in cents:
> `["1", "2", "5", "10", "20", "50", "100", "200"]`, i.e. `0=1c, 1=2c, 2=5c,
> 3=10c, 4=20c, 5=50c, 6=100c (1€), 7=200c (2€)`. `DENOM_TO_INDEX` is the inverse
> map. Both datasets share this ordering, so their labels are directly comparable.

## `SingleCoinDataset`

`SingleCoinDataset(root, transform=None, limit=None, *, split=None, seed=0,
test_split=0.2, val_split=0.2, pad=0.0, min_size=1)` reads single-coin crops.
`root` may be either:

- a **single-coin crop directory** (`images/` + `labels/`, one line per label), or
- a **raw multi-coin dataset directory**, in which case it crops **on the fly, in
  memory** (nothing is written to disk).

`pad`/`min_size` are passed to the crop step. `limit` caps the number of samples
(for quick smoke tests).

### Deterministic split

When `root` is a **raw multi-coin dataset** (or a pre-cropped directory), pass
`split="train"` / `"val"` / `"test"` (or `None` for all images). The split is
computed **at the image level** from a fixed `seed` — every coin that belongs to
a source image is assigned to the same split, so two coins from the same image
never end up in different splits (which would leak information). The split is
purely in-memory and deterministic.

- `test_split` (default `0.2`) is held out as `test`.
- `val_split` (default `0.2`) of the remaining pool is held out as `val`.
- `train` is what is left.

The `single-coin` and `euro-coin-raw-segmentation` datasets share the same split
because they operate on the same image stems (`data/split.py`).

```python
train_ds = dt.SingleCoinDataset(root, transform=t, split="train", seed=0)
val_ds   = dt.SingleCoinDataset(root, transform=t, split="val",   seed=0)
test_ds  = dt.SingleCoinDataset(root, transform=t, split="test",  seed=0)
```

## `crop_dataset`

`crop_dataset(source_dir, out_dir, pad=0.0, min_size=1, overwrite=False)` cuts
every coin in a multi-coin YOLO dataset into its own image + single-line label
in `out_dir`. It returns a `CropSummary` of written/skipped counts. This is what
the `coin_cntr crop` subcommand calls.

## `EuroCoinDetectionDataset`

`EuroCoinDetectionDataset(root, split="test", transform=None, limit=None, *,
min_size=1)` reads a **Roboflow YOLOv5-OBB** detection split. It handles the
10-field OBB label lines (`x1 y1 x2 y2 x3 y3 x4 y4 <denomination> 0`, pixel
corners) and crops each coin to its axis-aligned box on the fly. The
denomination (in cents) is mapped to the shared `CLASS_NAMES` index, so labels
are directly comparable with `SingleCoinDataset`.

Use it to evaluate a classifier on held-out data, e.g.:

```bash
uv run coin_cntr dino-single eval \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-detection \
  --split test --test
```

`--dataset-name` selects the registered dataset kind, `--split` picks the split
directory, and `--test` evaluates the whole split without a train/val split.

## `MultiCoinSegmentationDataset`

`MultiCoinSegmentationDataset(root, split="train", transform=None, limit=None,
*, min_size=1)` reads a **Roboflow YOLOv5-OBB** split as **full multi-coin
images** plus a per-patch label map. It reuses `parse_obb_line` /
`_find_image` from `euro_coin_detection.py`, rasterizes every coin's oriented-box
corners into a high-resolution class mask, and **majority-pools** it down to the
patch grid (see `SegmentationTransform` in `data/transforms.py`).

The label space is `num_classes + 1`: index `0` = background and `1..8` = the
denominations in `CLASS_NAMES` order (so labels are comparable with the other
datasets). `min_size` skips tiny coins.

Requires a `SegmentationTransform` (pass
`transform=build_segmentation_transforms(img_size)`), because the target is a
`[grid, grid]` label map, not a single integer class. `img_size` must be
divisible by the backbone's patch size (16 for DINOv3 ViT-B/16).

Use it to train/evaluate the segmentation model:

```bash
uv run coin_cntr dino-seg train \
  --dataset datasets/euro-coin-detection-tfngl \
  --dataset-name euro-coin-segmentation \
  --split train
```

## `RawMultiCoinSegmentationDataset`

`RawMultiCoinSegmentationDataset(root, transform=None, limit=None, *, split=None,
seed=0, test_split=0.2, val_split=0.2, min_size=1)` reads a **raw multi-coin
dataset** — `images/` + `labels/` at the dataset root, one plain YOLO box per
line (`class cx cy w h`, normalized), and **no** split folders. It is used for
the original `euro-coins-dataset` (`datasets/euro-coins-dataset`).

It supports the same deterministic image-level split as `SingleCoinDataset`
(`split`/`seed`/`test_split`/`val_split`, see [Deterministic
split](#deterministic-split)), so `dino-seg` and `dino-single` see exactly the
same train/val/test images.

Like `MultiCoinSegmentationDataset`, it returns full images plus a `[grid, grid]`
patch label map. Each YOLO box is converted to an axis-aligned rectangle, then
rasterized and majority-pooled down to the patch grid by `SegmentationTransform`.
The YOLO class indices are the canonical denomination indices (`0..7` in
`CLASS_NAMES` order), so the labels are directly comparable with the other
datasets.

Requires a `SegmentationTransform` (pass
`transform=build_segmentation_transforms(img_size)`). Use it to evaluate the
segmentation model on the original dataset as a second validation set:

```bash
uv run coin_cntr dino-seg eval \
  --dataset datasets/euro-coins-dataset \
  --dataset-name euro-coin-raw-segmentation \
  --test
```

## Unified pipeline, augmentation and synthetic images

The **unified** datasets (`unified-single`, `unified-segmentation`) are what the
CLI builds by default. They read one or more dataset roots (any mix of the three
formats), normalize them via `read_image_records`, assign a deterministic
image-level split, and apply optional augmentation / synthetic images.

### Combining datasets

Pass several dataset roots to combine them into one training set. Coins from the
same source image always stay in the same split, even across datasets (the split
is derived from the image stems).

```bash
# Combine the two downloaded datasets into one single-coin training set
uv run coin_cntr dino-single train \
  --dataset datasets/euro-coins-dataset,datasets/custom-coin-ds \
  --dataset datasets/euro-coin-detection-tfngl
```

`--dataset` is repeatable and/or comma-separated. It may also be a directory
list in the config.

### Augmentation

Augmentation is **on by default** for the unified datasets and is controlled by
`AugmentationConfig` (`data/augment.py`). It supports:

* **90° rotation** (`rotation_prob`).
* **color jitter** — brightness / contrast / saturation / hue (`color_prob`,
  `brightness`, `contrast`, `saturation`, `hue`).
* **context crop** (`context_crop`, `context_crop_prob`, `context_scale_range`)
  — for single-coin classification, crop a region that contains the target coin
  and **avoids the other coins** (instead of the tight bounding box).

```bash
# Turn augmentation off
uv run coin_cntr dino-single train --no-aug

# Tweak individual knobs
uv run coin_cntr dino-single train \
  --aug-rotation-prob 0.8 --aug-color-prob 0.6 \
  --aug-context-scale-min 2.0 --aug-context-scale-max 4.0 \
  --no-context-crop
```

### Synthetic images

`SyntheticConfig` (`data/synthetic.py`) enables **on-the-fly** synthetic
coin-on-table images: real coin crops are cut into circular templates and
composited onto background (table) images from `datasets/backgrounds/`. Nothing
is written to disk; the number of synthetic images is unbounded.

```bash
# Enable synthetic images (30% of samples replaced by synthetic ones)
uv run coin_cntr dino-single train --synthetic --synthetic-prob 0.3

# Expand each epoch with 5× synthetic samples (adds 5 fresh synthetic samples per
# real sample, so every real sample is still seen each epoch)
uv run coin_cntr dino-single train --synthetic --synthetic-ratio 5

# Multi-coin segmentation with synthetic full images (up to 6 coins each)
uv run coin_cntr dino-seg train \
  --synthetic --synthetic-prob 0.4 --synthetic-coins 6
```

There are two ways to mix synthetic images: `--synthetic-prob` *replaces* a
fraction of each epoch (the epoch stays the same size), while `--synthetic-ratio`
*expands* the epoch by appending `ratio` fresh synthetic samples per real sample.
For a small real dataset, `--synthetic-ratio` is usually preferable. Validation
always uses clean real data (no augmentation or synthetic samples).

Generating synthetic images is CPU-bound, so use `--num-workers N` (e.g. `4–8`)
so the data pipeline runs in parallel with the GPU; otherwise the GPU often idles
waiting for batches.

Backgrounds are loaded once and downsampled to `--synthetic-background-size`
(default `1024`), so high-res table images (e.g. 4000×3000) are not kept at full
size in memory. The synthetic composition is scale-invariant (the coin size and
the crop side both scale with the background), so this only affects texture
resolution, not the look, while cutting the per-sample generation cost by ~10×.

See `AugmentationConfig` / `SyntheticConfig` for the full field list; every field
can be set via a `--aug-*` / `--synthetic-*` CLI flag (see
[`cli.md`](cli.md)).

## Adding a new dataset

1. Add a `description.json` to the dataset directory describing its format (see
   `data/annotations.py` `DatasetInfo` / `normalize_format`), or extend
   `read_image_records` in `data/reader.py` with a new format branch.
2. The dataset is then consumable through the unified pipeline — no new
   `Dataset` subclass is needed in the common case.
3. To expose a specific registered kind, subclass `UnifiedCoinDataset` (or add a
   convenience wrapper) and register it:
   `register_dataset("<name>")(MyDataset)` in `data/__init__.py`.
4. Set its path via the CLI `--dataset` or the `TrainConfig.dataset` default in
   `src/coin_cntr/config.py`.

Keep the `images/` + `labels/` YOLO convention where possible. For multi-coin
images (several coins per image), a single-class-per-crop dataset is **not**
suitable — add a dataset that reads all boxes per image and a corresponding
model/head (see `models.md`). `MultiCoinSegmentationDataset` is the reference
implementation of that pattern.

### Image orientation (EXIF)

Phone-camera JPEGs often carry an EXIF orientation tag: the stored pixels are
rotated, and the image must be rotated back before it is displayed. Dataset
annotation tools display the **correctly-oriented** image, so bounding boxes are
expressed in that oriented space.

The reader and the unified dataset therefore **always apply the EXIF orientation**
when they open a source image and when they compute the pixel-space box
coordinates (`data/images.py` — `open_image` / `image_size`). If this were
skipped, a 4000×3000 landscape JPEG with orientation 6 (which displays as a
3000×4000 portrait) would have every box rotated 90° away from the coin,
producing empty crops, crops with the wrong coin, and coins cut in half.

> The images in `datasets/custom-coin-ds` are 4000×3000 phone photos; a couple
> carry orientation 6, so their boxes only align once the orientation is applied.
