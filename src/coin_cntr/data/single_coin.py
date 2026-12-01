"""Single-coin classification dataset.

The dataset is a directory of single-coin crops (``images/`` + ``labels/`` in
YOLO format) where every image contains exactly one coin. The label is always
``class 0.5 0.5 1.0 1.0``, so the class is simply the first token of the label
file.

The crops are usually produced from a raw multi-coin dataset with
:func:`coin_cntr.data.crop.crop_dataset`. This dataset can either point at an
existing crop directory, or be given the raw multi-coin dataset and crop on
demand (optionally caching the result on disk).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.crop import crop_dataset

#: Class index -> denomination in cents. Verified against the source
#: ``euro-coins-dataset`` images: 0=1c, 1=2c, 2=5c, 3=10c, 4=20c, 5=50c,
#: 6=100c (1EUR), 7=200c (2EUR).
CLASS_NAMES = ["1", "2", "5", "10", "20", "50", "100", "200"]

#: Denomination (cents) -> class index.
DENOM_TO_INDEX = {int(name): idx for idx, name in enumerate(CLASS_NAMES)}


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


class SingleCoinDataset(Dataset):
    """Single-coin crops + their class label.

    Parameters
    ----------
    root:
        Either a directory of single-coin crops (``images/`` + ``labels/``), or
        a raw multi-coin dataset directory that should be cropped on demand.
    transform:
        Optional callable applied to each image.
    limit:
        Cap the number of samples (for quick smoke tests).
    cache:
        When ``root`` is a raw multi-coin dataset, write the generated crops to
        ``root / "single_coin"`` and reuse them on later loads. When ``False``,
        crops are written to a temporary directory that is not reused.
    pad, min_size:
        Passed through to :func:`crop_dataset` when cropping on demand.
    """

    def __init__(
        self,
        root: Path,
        transform=None,
        limit: int | None = None,
        *,
        cache: bool = True,
        pad: float = 0.0,
        min_size: int = 1,
    ):
        self.transform = transform
        root = Path(root)

        if _looks_like_crops(root):
            self.crop_root = root
        else:
            # Raw multi-coin dataset: crop on demand.
            if cache:
                self.crop_root = root / "single_coin"
                if not _looks_like_crops(self.crop_root):
                    crop_dataset(root, self.crop_root, pad=pad, min_size=min_size)
            else:
                self.crop_root = Path(tempfile.mkdtemp(prefix="coin_crops_"))
                crop_dataset(root, self.crop_root, pad=pad, min_size=min_size)

        self.samples: list[tuple[Path, int]] = []
        self._load_samples(limit)

    def _load_samples(self, limit: int | None) -> None:
        labels_dir = self.crop_root / "labels"
        images_dir = self.crop_root / "images"
        for lf in sorted(labels_dir.glob("*.txt")):
            text = lf.read_text().strip()
            if not text:
                continue
            cls = int(text.split()[0])
            img = images_dir / f"{lf.stem}.jpg"
            if not img.exists():
                raise FileNotFoundError(f"Missing image for {lf}: {img}")
            self.samples.append((img, cls))
            if limit is not None and len(self.samples) >= limit:
                break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        img_path, cls = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, cls
