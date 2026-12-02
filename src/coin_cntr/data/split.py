"""Deterministic image-level train/val/test splits for raw multi-coin datasets.

A raw multi-coin dataset (e.g. ``datasets/euro-coins-dataset``) stores images in
``images/`` and one YOLO label file per image in ``labels/``, with **no** split
folders. Splitting such a dataset at the *sample* level (i.e. on single-coin
crops) can put two coins from the same source image into different splits, which
leaks information. To prevent that, the split is computed over **image stems**:
every coin that belongs to a given image is assigned to the same split.

The split is derived purely in-memory from a fixed seed (``random.Random(seed)``)
so it is reproducible across runs and across datasets (the single-coin and
segmentation datasets share the same split because they operate on the same image
stems).
"""

from __future__ import annotations

import random
from pathlib import Path

#: Valid split names.
SPLITS = ("train", "val", "test")


def image_stems(root: Path) -> list[str]:
    """Return the sorted list of image stems (label-file stems) in a raw dataset.

    The stems are taken from the ``labels/`` directory, one label file per image,
    so they are stable and independent of the image extension.
    """
    labels_dir = Path(root) / "labels"
    if not labels_dir.is_dir():
        return []
    return sorted(lf.stem for lf in labels_dir.glob("*.txt"))


def partition_stems(
    stems: list[str], seed: int, test_split: float, val_split: float
) -> dict[str, list[str]]:
    """Deterministically partition ``stems`` into ``train``/``val``/``test``.

    The list is shuffled with ``random.Random(seed)`` and then split:
    ``test_split`` of the whole pool is held out as ``test``, and ``val_split``
    of the remaining pool is held out as ``val``. ``train`` is what is left.
    """
    rng = random.Random(seed)
    shuffled = list(stems)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = int(round(n * test_split))
    test = shuffled[:n_test]
    rest = shuffled[n_test:]

    n_val = int(round(len(rest) * val_split))
    val = rest[:n_val]
    train = rest[n_val:]

    return {
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
    }


def split_image_stems(
    root: Path, split: str, seed: int, test_split: float, val_split: float
) -> list[str]:
    """Return the sorted image stems for one split of a raw dataset.

    Parameters
    ----------
    root:
        A raw multi-coin dataset directory (``images/`` + ``labels/``).
    split:
        One of ``"train"``, ``"val"``, ``"test"``.
    seed:
        Fixed seed for the in-memory split.
    test_split:
        Fraction of the pool held out as ``test``.
    val_split:
        Fraction of the remaining pool held out as ``val``.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    parts = partition_stems(image_stems(root), seed, test_split, val_split)
    return parts[split]
