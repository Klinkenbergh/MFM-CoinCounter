"""Single-coin classification dataset.

The dataset yields one crop per coin plus its class label. It is a thin wrapper
over :class:`~coin_cntr.data.unified.UnifiedCoinDataset` (task
``"classification"``), so it reads any of the supported on-disk formats and
normalizes them through the shared reader:

* a pre-cropped single-coin directory (``images/`` + ``labels/``, one line each),
* a raw multi-coin dataset (``images/`` + ``labels/``, YOLO boxes) cropped on the
  fly, or
* a Roboflow OBB export (``train/valid/test`` folders).

When a raw multi-coin dataset is used, coins are split **at the image level** (see
:mod:`coin_cntr.data.split`), so coins from the same source image never end up in
different splits. The split is derived in-memory from a fixed seed.
"""

from __future__ import annotations

from pathlib import Path

from torch import Tensor

from coin_cntr.data.annotations import CLASS_NAMES, DENOM_TO_INDEX  # noqa: F401  (re-export)
from coin_cntr.data.unified import UnifiedCoinDataset

__all__ = ["SingleCoinDataset", "CLASS_NAMES", "DENOM_TO_INDEX"]


class SingleCoinDataset(UnifiedCoinDataset):
    """Single-coin crops + their class label.

    Parameters
    ----------
    root:
        A dataset directory (pre-cropped single-coin, raw multi-coin YOLO, or
        Roboflow OBB). See :class:`~coin_cntr.data.unified.UnifiedCoinDataset`.
    transform:
        Optional callable applied to each crop.
    limit:
        Cap the number of samples (for quick smoke tests).
    split:
        Which split to use: ``"train"``, ``"val"``, ``"test"`` or ``None`` (all
        images). The split is computed at the *image* level so coins from the same
        source image stay together.
    seed, test_split, val_split:
        Deterministic in-memory split parameters (see :mod:`coin_cntr.data.split`).
    pad, min_size:
        Passed through to the crop step.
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
        return_raw: bool = False,
        max_source_size: int = 0,
    ):
        super().__init__(
            root,
            task="classification",
            transform=transform,
            limit=limit,
            split=split,
            seed=seed,
            test_split=test_split,
            val_split=val_split,
            augment=None,
            pad=pad,
            min_size=min_size,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        return super().__getitem__(idx)
