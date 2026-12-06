"""Euro-coin detection dataset (Roboflow YOLOv5-OBB export).

Roboflow exports oriented bounding boxes (OBB) in a 10-field-per-line format::

    x1 y1 x2 y2 x3 y3 x4 y4 <class> <difficulty>

where ``x1..y4`` are the four corner points of the (possibly rotated) box in
**pixel** coordinates, ``<class>`` is the coin denomination in cents (one of
``1, 2, 5, 10, 20, 50, 100, 200``) and ``<difficulty>`` is a trailing flag that
is always ``0`` in these exports.

The dataset is split into ``train/``, ``valid/`` and ``test/`` directories, each
holding an ``images/`` folder and a ``labelTxt/`` folder.

:class:`EuroCoinDetectionDataset` is a thin wrapper over
:class:`~coin_cntr.data.unified.UnifiedCoinDataset` (task ``"classification"``):
each coin is cropped to its axis-aligned bounding box and the denomination is
mapped to the **same** class index the original dataset uses (see
:data:`CLASS_NAMES`), so labels are directly comparable. The utility functions
(:func:`parse_obb_line`, :func:`corners_to_aabb`) are kept for reuse.
"""

from __future__ import annotations

from pathlib import Path

from torch import Tensor

from coin_cntr.data.annotations import CLASS_NAMES, DENOM_TO_INDEX  # noqa: F401  (re-export)
from coin_cntr.data.unified import UnifiedCoinDataset

#: Valid split directory names in a Roboflow export.
_SPLITS = ("train", "valid", "test")

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

__all__ = [
    "CLASS_NAMES",
    "DENOM_TO_INDEX",
    "EuroCoinDetectionDataset",
    "corners_to_aabb",
    "parse_obb_line",
]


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


class EuroCoinDetectionDataset(UnifiedCoinDataset):
    """Single-coin crops over a Roboflow OBB euro-coin detection split.

    Parameters
    ----------
    root:
        The dataset directory (e.g. ``datasets/euro-coin-detection-tfngl``).
    split:
        Which split to read: ``"train"``, ``"valid"`` or ``"test"`` (or the
        canonical ``"val"``, which maps to the ``valid`` folder).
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
        return_raw: bool = False,
        max_source_size: int = 0,
    ):
        super().__init__(
            root,
            task="classification",
            transform=transform,
            limit=limit,
            split=split,
            min_size=min_size,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        return super().__getitem__(idx)
