"""Multi-coin segmentation dataset (Roboflow YOLOv5-OBB export).

This dataset is for the **patch-level** segmentation model. Each training sample
is a *full* image (which may contain several coins) together with a patch-grid
label map: the image is fed to a ViT backbone that emits one token per patch, and
every patch is labelled with the coin denomination covering it (``0`` =
background, ``1..8`` = denominations in :data:`CLASS_NAMES` order).

It is a thin wrapper over :class:`~coin_cntr.data.unified.UnifiedCoinDataset`
(task ``"segmentation"``), reading the ``train/``, ``valid/`` and ``test/`` splits
of the ``euro-coin-detection-tfngl`` dataset (a Roboflow YOLOv5-OBB export). The
oriented-box corners of every coin are rasterized into a high-resolution class
mask, which is then majority-pooled down to the patch grid (see
:class:`coin_cntr.data.transforms.SegmentationTransform`).
"""

from __future__ import annotations

from pathlib import Path

from torch import Tensor

from coin_cntr.data.unified import UnifiedCoinDataset


class MultiCoinSegmentationDataset(UnifiedCoinDataset):
    """Full multi-coin images + per-patch class labels.

    Parameters
    ----------
    root:
        The dataset directory (e.g. ``datasets/euro-coin-detection-tfngl``).
    split:
        Which split to read: ``"train"``, ``"valid"`` or ``"test"`` (or the
        canonical ``"val"``, which maps to the ``valid`` folder).
    transform:
        A :class:`~coin_cntr.data.transforms.SegmentationTransform` (required).
    limit:
        Cap the number of images (for quick smoke tests).
    min_size:
        Skip coins whose axis-aligned box is smaller than this in either dimension.
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        transform=None,
        limit: int | None = None,
        *,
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
            min_size=min_size,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return super().__getitem__(idx)
