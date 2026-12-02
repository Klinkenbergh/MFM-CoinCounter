"""Single-coin classification dataset.

The dataset is a directory of single-coin crops (``images/`` + ``labels/`` in
YOLO format) where every image contains exactly one coin. The label is always
``class 0.5 0.5 1.0 1.0``, so the class is simply the first token of the label
file.

The crops are usually produced from a raw multi-coin dataset with
:func:`coin_cntr.data.crop.crop_dataset`. This dataset can either point at an
existing crop directory, or be given the raw multi-coin dataset and crop **on the
fly, in memory** (nothing is written to disk).

When the raw multi-coin dataset is used, the coins are split **at the image
level** (see :mod:`coin_cntr.data.split`): every coin belonging to a source image
is assigned to the same train/val/test split, so two coins from the same image
never end up in different splits. The split is derived in-memory from a fixed
seed.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.crop import bbox_to_pixels, clamp, parse_label_line
from coin_cntr.data.split import image_stems, partition_stems, split_image_stems

#: Class index -> denomination in cents. Verified against the source
#: ``euro-coins-dataset`` images: 0=1c, 1=2c, 2=5c, 3=10c, 4=20c, 5=50c,
#: 6=100c (1EUR), 7=200c (2EUR).
CLASS_NAMES = ["1", "2", "5", "10", "20", "50", "100", "200"]

#: Denomination (cents) -> class index.
DENOM_TO_INDEX = {int(name): idx for idx, name in enumerate(CLASS_NAMES)}

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


def _looks_like_crops(root: Path) -> bool:
    """True if ``root`` already contains a single-coin crop directory.

    A crop directory has ``images/`` + ``labels/`` and every label file has
    exactly one (non-empty) line — i.e. one coin per image. A raw multi-coin
    dataset has multiple lines per label file.
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return False
    for lf in labels_dir.glob("*.txt"):
        lines = [ln for ln in lf.read_text().splitlines() if ln.strip()]
        if len(lines) > 1:
            return False
    return True


def _padded_box(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int, pad: float
) -> tuple[float, float, float, float]:
    """Return the padded, clamped pixel bbox ``(x1, y1, x2, y2)`` for a coin."""
    x1, y1, x2, y2 = bbox_to_pixels(cx, cy, w, h, img_w, img_h)
    if pad > 0:
        pad_x = pad * (x2 - x1)
        pad_y = pad * (y2 - y1)
        x1 -= pad_x
        y1 -= pad_y
        x2 += pad_x
        y2 += pad_y
    return clamp(x1, y1, x2, y2, img_w, img_h)


class SingleCoinDataset(Dataset):
    """Single-coin crops + their class label.

    Parameters
    ----------
    root:
        Either a directory of single-coin crops (``images/`` + ``labels/``), or
        a raw multi-coin dataset directory that should be cropped on the fly.
    transform:
        Optional callable applied to each crop.
    limit:
        Cap the number of samples (for quick smoke tests).
    split:
        Which split to use when ``root`` is a raw multi-coin dataset:
        ``"train"``, ``"val"``, ``"test"`` or ``None`` (all images). The split is
        computed at the *image* level so coins from the same source image stay
        together.
    seed, test_split, val_split:
        Deterministic in-memory split parameters (see
        :mod:`coin_cntr.data.split`).
    pad, min_size:
        Passed through to the on-the-fly crop step.
    """

    def __init__(
        self,
        root: Path,
        transform=None,
        limit: int | None = None,
        *,
        split: str | None = None,
        seed: int = 0,
        test_split: float = 0.2,
        val_split: float = 0.2,
        pad: float = 0.0,
        min_size: int = 1,
    ):
        self.transform = transform
        self.pad = pad
        self.min_size = min_size
        root = Path(root)

        if _looks_like_crops(root):
            # Pre-cropped single-coin directory: read the crops directly.
            self._load_crop_samples(root, split, seed, test_split, val_split, limit)
        else:
            # Raw multi-coin dataset: crop on the fly, in memory only.
            self._load_raw_samples(root, split, seed, test_split, val_split, limit)

    def _load_crop_samples(
        self, root: Path, split: str | None, seed: int, test_split: float, val_split: float, limit: int | None
    ) -> None:
        labels_dir = root / "labels"
        images_dir = root / "images"
        allowed = None
        if split in ("train", "val", "test"):
            parts = partition_stems(image_stems(root), seed, test_split, val_split)
            allowed = set(parts[split])

        self.samples: list[tuple[Path, int]] = []
        for lf in sorted(labels_dir.glob("*.txt")):
            if allowed is not None and lf.stem not in allowed:
                continue
            text = lf.read_text().strip()
            if not text:
                continue
            cls = int(text.split()[0])
            img = _find_image(images_dir, lf.stem)
            if img is None:
                raise FileNotFoundError(f"Missing image for {lf}")
            self.samples.append((img, cls))
            if limit is not None and len(self.samples) >= limit:
                break

    def _load_raw_samples(
        self, root: Path, split: str | None, seed: int, test_split: float, val_split: float, limit: int | None
    ) -> None:
        images_dir = root / "images"
        labels_dir = root / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise ValueError(f"expected 'images' and 'labels' under {root}")

        #: list of (image_path, pixel_bbox, class)
        self.samples: list[tuple[Path, tuple[float, float, float, float], int]] = []
        if split in ("train", "val", "test"):
            stems = split_image_stems(root, split, seed, test_split, val_split)
        else:
            stems = image_stems(root)
        for stem in stems:
            image_path = _find_image(images_dir, stem)
            if image_path is None:
                continue
            with Image.open(image_path) as im:
                img_w, img_h = im.size
            label_path = labels_dir / f"{stem}.txt"
            for line in label_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cls, cx, cy, w, h = parse_label_line(line)
                except ValueError:
                    continue
                box = _padded_box(cx, cy, w, h, img_w, img_h, self.pad)
                if (box[2] - box[0]) < self.min_size or (box[3] - box[1]) < self.min_size:
                    continue
                self.samples.append((image_path, box, cls))
                if limit is not None and len(self.samples) >= limit:
                    return

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        sample = self.samples[idx]
        if len(sample) == 2:
            img_path, cls = sample
            with Image.open(img_path) as im:
                crop = im.convert("RGB")
        else:
            img_path, box, cls = sample
            with Image.open(img_path) as im:
                box = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise RuntimeError(f"degenerate crop for {img_path}")
                crop = im.convert("RGB").crop(box)
        if self.transform is not None:
            crop = self.transform(crop)
        return crop, cls
