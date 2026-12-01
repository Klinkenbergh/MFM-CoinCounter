"""Euro-coin detection dataset (Roboflow YOLOv5-OBB export).

Roboflow exports oriented bounding boxes (OBB) in a 10-field-per-line format::

    x1 y1 x2 y2 x3 y3 x4 y4 <class> <difficulty>

where ``x1..y4`` are the four corner points of the (possibly rotated) box in
**pixel** coordinates, ``<class>`` is the coin denomination in cents (one of
``1, 2, 5, 10, 20, 50, 100, 200``) and ``<difficulty>`` is a trailing flag that
is always ``0`` in these exports.

The dataset is split into ``train/``, ``valid/`` and ``test/`` directories, each
holding an ``images/`` folder and a ``labelTxt/`` folder (note: Roboflow names the
label folder ``labelTxt``, not ``labels``).

To reuse the single-coin classifier (trained on :class:`SingleCoinDataset`), each
coin is cropped to its axis-aligned bounding box and the denomination is mapped to
the **same class index** the original dataset uses (see :data:`CLASS_NAMES`), so
labels are directly comparable.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.crop import clamp
from coin_cntr.data.single_coin import CLASS_NAMES, DENOM_TO_INDEX

#: Valid split directory names in a Roboflow export.
_SPLITS = ("train", "valid", "test")

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_obb_line(line: str) -> tuple[int, list[tuple[float, float]]]:
    """Parse a Roboflow OBB label line into ``(class_index, corners)``.

    ``corners`` is a list of four ``(x, y)`` pixel points. The class field holds
    the denomination in cents, which is mapped to the canonical class index.
    """
    parts = line.split()
    if len(parts) != 10:
        raise ValueError(f"expected 10 values, got {len(parts)}: {line!r}")
    xs = [float(parts[0]), float(parts[2]), float(parts[4]), float(parts[6])]
    ys = [float(parts[1]), float(parts[3]), float(parts[5]), float(parts[7])]
    denomination = int(float(parts[8]))
    if denomination not in DENOM_TO_INDEX:
        raise ValueError(f"unknown denomination {denomination!r} in: {line!r}")
    return DENOM_TO_INDEX[denomination], list(zip(xs, ys))


def corners_to_aabb(corners: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """Return the axis-aligned bounding box ``(x1, y1, x2, y2)`` of four corners."""
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


class EuroCoinDetectionDataset(Dataset):
    """Single-coin crops over a Roboflow OBB euro-coin detection split.

    Parameters
    ----------
    root:
        The dataset directory (e.g. ``datasets/euro-coin-detection-tfngl``).
    split:
        Which split to read: ``"train"``, ``"valid"`` or ``"test"``.
    transform:
        Optional callable applied to each crop.
    limit:
        Cap the number of samples (for quick smoke tests).
    min_size:
        Skip coins whose axis-aligned box is smaller than this in either dimension.
    """

    def __init__(
        self,
        root: Path,
        split: str = "test",
        transform=None,
        limit: int | None = None,
        *,
        min_size: int = 1,
    ):
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        self.transform = transform
        self.min_size = min_size
        root = Path(root)
        self.split = split
        self.images_dir = root / split / "images"
        self.labels_dir = root / split / "labelTxt"
        if not self.images_dir.is_dir() or not self.labels_dir.is_dir():
            raise ValueError(
                f"expected '{split}/images' and '{split}/labelTxt' under {root}"
            )

        self.samples: list[tuple[Path, tuple[float, float, float, float], int]] = []
        self._load_samples(limit)

    def _load_samples(self, limit: int | None) -> None:
        for lf in sorted(self.labels_dir.glob("*.txt")):
            image_path = _find_image(self.images_dir, lf.stem)
            if image_path is None:
                continue
            for line in lf.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cls, corners = parse_obb_line(line)
                except ValueError:
                    continue
                x1, y1, x2, y2 = corners_to_aabb(corners)
                if (x2 - x1) < self.min_size or (y2 - y1) < self.min_size:
                    continue
                self.samples.append((image_path, (x1, y1, x2, y2), cls))
                if limit is not None and len(self.samples) >= limit:
                    return

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        image_path, (x1, y1, x2, y2), cls = self.samples[idx]
        with Image.open(image_path) as im:
            img_w, img_h = im.size
            box = clamp(x1, y1, x2, y2, img_w, img_h)
            # Clamp may produce float bounds; round to ints for PIL.
            box = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
            if box[2] <= box[0] or box[3] <= box[1]:
                raise RuntimeError(f"degenerate crop for {image_path}")
            crop = im.convert("RGB").crop(box)
        if self.transform is not None:
            crop = self.transform(crop)
        return crop, cls
