# Datasets

Datasets live under `datasets/` (git-ignored). Each dataset kind has its own
file under `src/coin_cntr/data/` and is registered by name in
`src/coin_cntr/data/__init__.py`. The current dataset is **single-coin**
(`data/single_coin.py`), and `data/crop.py` cuts a raw multi-coin YOLO dataset
into single-coin crops.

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

> **Note:** the mapping from class index → real denomination (e.g. 1c, 2c, 5c,
> 10c, 20c, 50c, 1€, 2€) is **not defined** anywhere in the repo yet. If a task
> needs the real coin names, add a `CLASS_NAMES` list (e.g. in the dataset
> module) and keep it consistent with the label indices.

## `SingleCoinDataset`

`SingleCoinDataset(root, transform=None, limit=None, *, cache=True, pad=0.0,
min_size=1)` reads single-coin crops. `root` may be either:

- a **single-coin crop directory** (`images/` + `labels/`, one line per label), or
- a **raw multi-coin dataset directory**, in which case it crops on demand.

When given a raw dataset, it cuts the coins into `root/single_coin` and reuses
them on later loads (pass `cache=False` to use a temporary directory that is not
reused). `pad`/`min_size` are passed to the crop step. `limit` caps the number
of samples (for quick smoke tests).

`CoinDataset` is kept as an alias of `SingleCoinDataset` for backwards
compatibility.

## `crop_dataset`

`crop_dataset(source_dir, out_dir, pad=0.0, min_size=1, overwrite=False)` cuts
every coin in a multi-coin YOLO dataset into its own image + single-line label
in `out_dir`. It returns a `CropSummary` of written/skipped counts. This is what
the `coin_cntr crop` subcommand calls.

## Adding a new dataset

1. Create a new file `src/coin_cntr/data/<name>.py` with a `Dataset` subclass.
2. Register it: `register_dataset("<name>")(MyDataset)` in `data/__init__.py`.
3. Set its path via the CLI `--dataset` or the `TrainConfig.dataset` default in
   `src/coin_cntr/config.py`.

Keep the `images/` + `labels/` YOLO convention where possible. For multi-coin
images (several coins per image), a single-class-per-crop dataset is **not**
suitable — add a dataset that reads all boxes per image and a corresponding
model/head (see `models.md`).
