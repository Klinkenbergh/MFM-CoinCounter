"""Multi-coin segmentation dataset (Roboflow YOLOv5-OBB export).

This dataset is for the **patch-level** segmentation model. Each training sample
is a *full* image (which may contain several coins) together with a patch-grid
label map: the image is fed to a ViT backbone that emits one token per patch, and
every patch is labelled with the coin denomination covering it (``0`` =
background, ``1..8`` = denominations in :data:`CLASS_NAMES` order).

It reads the ``train/``, ``valid/`` and ``test/`` splits of the
``euro-coin-detection-tfngl`` dataset (a Roboflow YOLOv5-OBB export). The
oriented-box corners of every coin are rasterized into a high-resolution class
mask, which is then majority-pooled down to the patch grid (see
:class:`coin_cntr.data.transforms.SegmentationTransform`).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.euro_coin_detection import (
    _SPLITS,
    _find_image,
    parse_obb_line,
)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MultiCoinSegmentationDataset(Dataset):
    """Full multi-coin images + per-patch class labels.

    Parameters
    ----------
    root:
        The dataset directory (e.g. ``datasets/euro-coin-detection-tfngl``).
    split:
        Which split to read: ``"train"``, ``"valid"`` or ``"test"``.
    transform:
        A :class:`~coin_cntr.data.transforms.SegmentationTransform` (required).
        Applied to ``(image, polygons, classes)`` and returns
        ``(image_tensor, patch_labels)``.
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

        #: list of (image_path, polygons, classes)
        self.samples: list[tuple[Path, list[list[tuple[float, float]]], list[int]]] = []
        self._load_samples(limit)

    def _load_samples(self, limit: int | None) -> None:
        for lf in sorted(self.labels_dir.glob("*.txt")):
            image_path = _find_image(self.images_dir, lf.stem)
            if image_path is None:
                continue
            polygons: list[list[tuple[float, float]]] = []
            classes: list[int] = []
            for line in lf.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cls, corners = parse_obb_line(line)
                except ValueError:
                    continue
                # Drop tiny coins (e.g. far-away coins that blur into the background).
                xs = [c[0] for c in corners]
                ys = [c[1] for c in corners]
                if (max(xs) - min(xs)) < self.min_size or (max(ys) - min(ys)) < self.min_size:
                    continue
                polygons.append(corners)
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
                    "MultiCoinSegmentationDataset requires a SegmentationTransform "
                    "(pass transform=build_segmentation_transforms(img_size))."
                )
            image, labels = self.transform(im, polygons, classes)
        return image, labels
