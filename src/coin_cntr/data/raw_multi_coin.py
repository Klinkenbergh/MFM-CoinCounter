"""Multi-coin segmentation over a raw YOLO bbox dataset.

The original ``euro-coins-dataset`` (``datasets/euro-coins-dataset``) stores its
labels as plain YOLO boxes — one line per coin, ``class cx cy w h`` (normalized)
— and has **no** ``train/``/``valid/``/``test/`` split folders.

This dataset reads such a raw multi-coin dataset as **full images** and builds the
per-patch label map for the segmentation model. It is a thin wrapper over
:class:`~coin_cntr.data.unified.UnifiedCoinDataset` (task ``"segmentation"``), so
it goes through the shared reader and the same image-level split.

The class indices in the YOLO labels are the canonical denomination indices
(``0..7`` in :data:`CLASS_NAMES` order) used everywhere else, so the resulting
labels are directly comparable with the other datasets.
"""

from __future__ import annotations

from pathlib import Path

from torch import Tensor

from coin_cntr.data.unified import UnifiedCoinDataset


class RawMultiCoinSegmentationDataset(UnifiedCoinDataset):
    """Full multi-coin images + per-patch labels from a raw YOLO bbox dataset.

    Parameters
    ----------
    root:
        The dataset directory (``images/`` + ``labels/``, YOLO format).
    transform:
        A :class:`~coin_cntr.data.transforms.SegmentationTransform` (required).
    limit:
        Cap the number of images (for quick smoke tests).
    split:
        Which split to use: ``"train"``, ``"val"``, ``"test"`` or ``None`` (all
        images). The split is computed at the *image* level in-memory from
        ``seed`` (see :mod:`coin_cntr.data.split`).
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
        return_raw: bool = False,
        max_source_size: int = 0,
    ):
        super().__init__(
            root,
            task="segmentation",
            transform=transform,
            limit=limit,
            split=split,
            seed=seed,
            test_split=test_split,
            val_split=val_split,
            augment=None,
            min_size=min_size,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return super().__getitem__(idx)
