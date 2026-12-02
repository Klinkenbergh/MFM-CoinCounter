"""Multi-coin segmentation over a raw YOLO bbox dataset.

The original ``euro-coins-dataset`` (``datasets/euro-coins-dataset``) stores its
labels as plain YOLO boxes — one line per coin, ``class cx cy w h`` (normalized)
— and has **no** ``train/``/``valid/``/``test/`` split folders: images live
directly in ``images/`` and labels in ``labels/`` at the dataset root.

This dataset reads such a raw multi-coin dataset as **full images** and builds the
per-patch label map for the segmentation model. Each YOLO box is converted into an
axis-aligned rectangle (its four corner points), rasterized into a high-resolution
class mask and majority-pooled down to the patch grid, exactly as
:class:`~coin_cntr.data.transforms.SegmentationTransform` does for the OBB export
(see :mod:`coin_cntr.data.multi_coin`).

The class indices in the YOLO labels are the canonical denomination indices
(``0..7`` in :data:`CLASS_NAMES` order) used everywhere else, so the resulting
labels are directly comparable with the other datasets.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.crop import parse_label_line
from coin_cntr.data.split import image_stems, split_image_stems

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


def bbox_to_polygon(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int
) -> list[tuple[float, float]]:
    """Convert a normalized YOLO box to four pixel corner points (clockwise)."""
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


class RawMultiCoinSegmentationDataset(Dataset):
    """Full multi-coin images + per-patch labels from a raw YOLO bbox dataset.

    Parameters
    ----------
    root:
        The dataset directory containing ``images/`` and ``labels/`` (YOLO format).
    transform:
        A :class:`~coin_cntr.data.transforms.SegmentationTransform` (required).
        Applied to ``(image, polygons, classes)`` and returns
        ``(image_tensor, patch_labels)``.
    limit:
        Cap the number of images (for quick smoke tests).
    split:
        Which split to use: ``"train"``, ``"val"``, ``"test"`` or ``None`` (all
        images). The split is computed at the *image* level in-memory from
        ``seed`` (see :mod:`coin_cntr.data.split`), so coins from the same source
        image stay together.
    seed, test_split, val_split:
        Deterministic in-memory split parameters.
    min_size:
        Skip coins whose axis-aligned box is smaller than this in either dimension.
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
        min_size: int = 1,
    ):
        self.transform = transform
        self.min_size = min_size
        self.split = split
        self.seed = seed
        self.test_split = test_split
        self.val_split = val_split
        root = Path(root)
        self.images_dir = root / "images"
        self.labels_dir = root / "labels"
        if not self.images_dir.is_dir() or not self.labels_dir.is_dir():
            raise ValueError(f"expected 'images' and 'labels' under {root}")

        #: list of (image_path, polygons, classes)
        self.samples: list[tuple[Path, list[list[tuple[float, float]]], list[int]]] = []
        self._load_samples(limit)

    def _load_samples(self, limit: int | None) -> None:
        if self.split in ("train", "val", "test"):
            stems = set(split_image_stems(
                self.images_dir.parent, self.split, self.seed, self.test_split, self.val_split
            ))
        else:
            stems = set(image_stems(self.images_dir.parent))
        for lf in sorted(self.labels_dir.glob("*.txt")):
            if lf.stem not in stems:
                continue
            image_path = _find_image(self.images_dir, lf.stem)
            if image_path is None:
                continue
            with Image.open(image_path) as im:
                img_w, img_h = im.size
            polygons: list[list[tuple[float, float]]] = []
            classes: list[int] = []
            for line in lf.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cls, cx, cy, w, h = parse_label_line(line)
                except ValueError:
                    continue
                # Drop tiny coins (e.g. far-away coins that blur into the background).
                if (w * img_w) < self.min_size or (h * img_h) < self.min_size:
                    continue
                polygons.append(bbox_to_polygon(cx, cy, w, h, img_w, img_h))
                classes.append(cls)
            if not polygons:
                continue
            self.samples.append((image_path, polygons, classes))
            if limit is not None and len(self.samples) >= limit:
                return

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        image_path, polygons, classes = self.samples[idx]
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            if self.transform is None:
                raise RuntimeError(
                    "RawMultiCoinSegmentationDataset requires a SegmentationTransform "
                    "(pass transform=build_segmentation_transforms(img_size))."
                )
            image, labels = self.transform(im, polygons, classes)
        return image, labels
