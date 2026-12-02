# Datasets

Datasets live under `datasets/` (git-ignored). Each dataset kind has its own
file under `src/coin_cntr/data/` and is registered by name in
`src/coin_cntr/data/__init__.py`. There are three registered kinds:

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
  such as the original `euro-coins-dataset`. Used to evaluate `dino-seg` on the
  original dataset as a **second, fully held-out validation set**.

`data/crop.py` cuts a raw multi-coin YOLO dataset into single-coin crops.

## Layout

```
datasets/euro-coins-dataset/
├── archive.zip          # original downloaded dataset archive
├── images/              # 150 multi-coin JPG images
├── labels/              # 150 YOLO label files (one bbox per coin per image)
└── single_coin/         # generated single-coin crops (by `coin_cntr crop`)
    ├── images/          # 336 crops (*.jpg)
    └── labels/          # 336 single-line labels (*.txt)
```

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

> **Class names:** `CLASS_NAMES` (defined in `data/single_coin.py`, re-exported
> from `coin_cntr.data`) maps class index → denomination in cents:
> `["1", "2", "5", "10", "20", "50", "100", "200"]`, i.e. `0=1c, 1=2c, 2=5c,
> 3=10c, 4=20c, 5=50c, 6=100c (1€), 7=200c (2€)`. `DENOM_TO_INDEX` is the inverse
> map. Both datasets share this ordering, so their labels are directly comparable.

## `SingleCoinDataset`

`SingleCoinDataset(root, transform=None, limit=None, *, cache=True, pad=0.0,
min_size=1)` reads single-coin crops. `root` may be either:

- a **single-coin crop directory** (`images/` + `labels/`, one line per label), or
- a **raw multi-coin dataset directory**, in which case it crops on demand.

When given a raw dataset, it cuts the coins into `root/single_coin` and reuses
them on later loads (pass `cache=False` to use a temporary directory that is not
reused). `pad`/`min_size` are passed to the crop step. `limit` caps the number
of samples (for quick smoke tests).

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

`RawMultiCoinSegmentationDataset(root, transform=None, limit=None, *, min_size=1)`
reads a **raw multi-coin dataset** — `images/` + `labels/` at the dataset root,
one plain YOLO box per line (`class cx cy w h`, normalized), and **no** split
folders. It is used for the original `euro-coins-dataset`
(`datasets/euro-coins-dataset`).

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

## Adding a new dataset

1. Create a new file `src/coin_cntr/data/<name>.py` with a `Dataset` subclass.
2. Register it: `register_dataset("<name>")(MyDataset)` in `data/__init__.py`.
3. Set its path via the CLI `--dataset` or the `TrainConfig.dataset` default in
   `src/coin_cntr/config.py`.

Keep the `images/` + `labels/` YOLO convention where possible. For multi-coin
images (several coins per image), a single-class-per-crop dataset is **not**
suitable — add a dataset that reads all boxes per image and a corresponding
model/head (see `models.md`). `MultiCoinSegmentationDataset` is the reference
implementation of that pattern.
