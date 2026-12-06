"""Unified coin dataset.

:class:`UnifiedCoinDataset` is the single dataset consumed by the training /
evaluation pipeline. It reads one or more datasets (any of the three formats),
normalizes them to :class:`ImageRecord`, assigns each image a split, and yields
samples for either task:

* **classification** — one sample per coin; each sample is a crop of that coin
  (tight bounding box, or a context crop that contains the coin but no other).
* **segmentation** — one sample per image; the full image plus a per-patch label
  map built from every coin in it.

Splits are always assigned at the **image** level (a dataset with pre-defined
``train/valid/test`` folders uses them; a raw dataset gets a deterministic
image-level split from a fixed seed). The cut into single coins happens *after*
the split, so coins from the same image always stay in the same split.

Augmentation (:class:`~coin_cntr.data.augment.AugmentationConfig`) and synthetic
images (:class:`~coin_cntr.data.synthetic.SyntheticGenerator`) are optional and
configurable.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from coin_cntr.data.annotations import CoinAnnotation
from coin_cntr.data.augment import (
    AugmentationConfig,
    apply_classification_augmentation,
    apply_segmentation_augmentation,
)
from coin_cntr.data.images import open_image
from coin_cntr.data.reader import read_image_records
from coin_cntr.data.synthetic import SyntheticConfig, SyntheticGenerator


def _polygons(annotations: list[CoinAnnotation]) -> list[list[tuple[float, float]]]:
    """Convert annotations' bounding boxes to 4-corner polygons (clockwise)."""
    polys = []
    for a in annotations:
        x1, y1, x2, y2 = a.bbox
        polys.append([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    return polys


def _prescale(
    image: Image.Image,
    annotations: list[CoinAnnotation],
    max_source_size: int,
) -> tuple[Image.Image, list[CoinAnnotation]]:
    """Downscale a source image (and its annotations) if it is too large.

    Ultra-high-resolution images (e.g. 4000x3000) are expensive to augment and
    crop on the CPU. If the longest side exceeds ``max_source_size``, the image
    is downscaled so its longest side fits within it, and the annotation boxes
    are rescaled to the new coordinate space. ``max_source_size <= 0`` disables
    the pre-scale.
    """
    w, h = image.size
    longest = max(w, h)
    if max_source_size <= 0 or longest <= max_source_size:
        return image, annotations
    scale = max_source_size / longest
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    image = image.resize((nw, nh), Image.LANCZOS)
    sx, sy = nw / w, nh / h
    scaled = []
    for a in annotations:
        x1, y1, x2, y2 = a.bbox
        scaled.append(CoinAnnotation(bbox=(x1 * sx, y1 * sy, x2 * sx, y2 * sy), cls=a.cls))
    return image, scaled


def _as_list(root) -> list[Path]:
    if isinstance(root, (list, tuple)):
        return [Path(r) for r in root]
    return [Path(root)]


class UnifiedCoinDataset(Dataset):
    """Normalize one or more coin datasets into train/val/test samples.

    Parameters
    ----------
    root:
        A dataset directory, or a list of dataset directories (any format).
    task:
        ``"classification"`` (one crop per coin) or ``"segmentation"`` (full
        image + per-patch label map).
    transform:
        For ``classification`` a single-image transform (resize + normalize); for
        ``segmentation`` a :class:`~coin_cntr.data.transforms.SegmentationTransform`.
    limit:
        Cap the number of samples (quick smoke tests).
    split:
        ``"train"``, ``"val"``, ``"test"`` or ``None`` (all images).
    seed, test_split, val_split:
        Deterministic image-level split parameters for raw/crop datasets.
    augment:
        Optional :class:`AugmentationConfig`; ``None`` disables augmentation.
    context_crop:
        Whether single-coin samples may use a context crop (only when ``augment``
        is set and its ``context_crop`` is True).
    pad:
        Padding around a tight bounding-box crop, as a fraction of the box size.
    min_size:
        Skip coins smaller than this (in pixels, either dimension).
    synthetic:
        Optional :class:`SyntheticConfig`; enables on-the-fly synthetic images.
    synthetic_prob:
        Fraction of samples *replaced* by synthetic ones (default 0 = off).
    synthetic_ratio:
        Number of synthetic samples *added per real sample* each epoch, so the
        epoch grows by ``synthetic_ratio * N`` (default 0 = off). When set, it
        takes precedence over ``synthetic_prob`` and every real sample is still
        seen every epoch.
    return_raw:
        Return **unresized** samples (``PIL.Image`` + label info) so a custom
        ``collate_fn`` can pick a per-batch resolution (dynamic sizing). When
        ``True`` the ``transform`` is ignored.
    max_source_size:
        Downscale any source image whose longest side exceeds this (in pixels)
        before cropping/augmenting, to avoid the CPU cost of touching huge
        images (e.g. 4000x3000). ``0`` disables the pre-scale.
    """

    def __init__(
        self,
        root,
        task: str = "classification",
        transform=None,
        limit: int | None = None,
        *,
        split: str | None = None,
        seed: int = 0,
        test_split: float = 0.2,
        val_split: float = 0.2,
        augment: AugmentationConfig | None = None,
        context_crop: bool = True,
        pad: float = 0.0,
        min_size: int = 1,
        synthetic: SyntheticConfig | None = None,
        synthetic_prob: float = 0.0,
        synthetic_ratio: float = 0.0,
        return_raw: bool = False,
        max_source_size: int = 0,
    ):
        if task not in ("classification", "segmentation"):
            raise ValueError(f"task must be 'classification' or 'segmentation', got {task!r}")
        self.task = task
        self.transform = transform
        self.return_raw = return_raw
        self.max_source_size = max_source_size
        self.augment = augment
        self.context_crop = context_crop
        self.pad = pad
        self.min_size = min_size
        self.synthetic_prob = synthetic_prob
        self.synthetic_ratio = synthetic_ratio
        self.synthetic = None
        self.seed = seed
        self._rng = random.Random(seed)

        roots = _as_list(root)
        records: list = []
        for r in roots:
            records.extend(read_image_records(r, split=split, seed=seed, test_split=test_split, val_split=val_split))

        if augment is not None and not augment.context_crop:
            self.context_crop = False

        # Build synthetic generator from the same roots (unless template_roots given).
        # It is used either to replace samples (``synthetic_prob``) or to extend the
        # epoch (``synthetic_ratio``), so enable it when either is set.
        if synthetic is not None and synthetic.enabled and (synthetic_prob > 0 or synthetic_ratio > 0):
            template_roots = synthetic.template_roots or roots
            template_records: list = []
            for tr in template_roots:
                template_records.extend(
                    read_image_records(tr, split=None, seed=seed, test_split=test_split, val_split=val_split)
                )
            gen_rng = random.Random(seed)
            self.synthetic = SyntheticGenerator.from_records(template_records, synthetic, gen_rng)

        self.samples = self._build_samples(records)
        if limit is not None and limit < len(self.samples):
            self.samples = self.samples[:limit]
        # In "expand" mode (``synthetic_ratio``) the dataset grows by N * ratio
        # synthetic samples appended after the real ones, so each epoch sees every
        # real sample *plus* ``ratio`` fresh synthetic ones per real sample.
        self._n_real = len(self.samples)
        self._synthetic_count = (
            int(round(self.synthetic_ratio * self._n_real)) if (self.synthetic is not None and self.synthetic_ratio > 0) else 0
        )

    # -- sample construction -------------------------------------------------

    def _filtered_annotations(self, annotations: list[CoinAnnotation]) -> list[CoinAnnotation]:
        return [a for a in annotations if (a.bbox[2] - a.bbox[0]) >= self.min_size and (a.bbox[3] - a.bbox[1]) >= self.min_size]

    def _build_samples(self, records):
        samples = []
        for rec in records:
            annotations = self._filtered_annotations(rec.annotations)
            if not annotations:
                continue
            if self.task == "classification":
                for i, target in enumerate(annotations):
                    others = [a.bbox for j, a in enumerate(annotations) if j != i]
                    samples.append((rec.image_path, target.bbox, target.cls, others))
            else:
                samples.append((rec.image_path, annotations))
        return samples

    # -- dataset protocol ----------------------------------------------------

    def __len__(self) -> int:
        return self._n_real + self._synthetic_count

    def __getitem__(self, idx: int):
        # In "expand" mode the first ``_n_real`` indices are real samples and the
        # remaining ``_synthetic_count`` generate fresh synthetic samples. The
        # legacy "replace" mode (``synthetic_prob``) is only used when not expanding.
        if self._synthetic_count > 0:
            if idx >= self._n_real:
                return self._synthetic_item()
        elif self.synthetic is not None and self.synthetic_prob > 0 and self._rng.random() < self.synthetic_prob:
            return self._synthetic_item()
        if self.task == "classification":
            return self._classification_item(self.samples[idx])
        return self._segmentation_item(self.samples[idx])

    def _load_image(self, image_path: Path) -> Image.Image:
        # EXIF-orient the image so its pixel space matches the box coordinates
        # the reader computed (both are in the display orientation).
        return open_image(image_path)

    def _classification_item(self, sample) -> tuple:
        image_path, target_bbox, cls, others = sample
        image = self._load_image(image_path)
        target = CoinAnnotation(bbox=target_bbox, cls=cls)
        annotations = [target] + [CoinAnnotation(bbox=o, cls=cls) for o in others]
        if self.max_source_size:
            image, annotations = _prescale(image, annotations, self.max_source_size)
        target = annotations[0]
        if self.augment is not None:
            crop, cls = apply_classification_augmentation(image, annotations, target, self._rng, self.augment)
        else:
            crop = self._tight_crop(image, target.bbox)
        if self.return_raw:
            return crop, cls
        if self.transform is not None:
            crop = self.transform(crop)
        return crop, cls

    def _tight_crop(self, image: Image.Image, bbox) -> Image.Image:
        from coin_cntr.data.crop import clamp

        img_w, img_h = image.size
        x1, y1, x2, y2 = clamp(*bbox, img_w, img_h)
        if self.pad > 0:
            pad_x = self.pad * (x2 - x1)
            pad_y = self.pad * (y2 - y1)
            x1 -= pad_x
            y1 -= pad_y
            x2 += pad_x
            y2 += pad_y
            x1, y1, x2, y2 = clamp(x1, y1, x2, y2, img_w, img_h)
        box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        if box[2] <= box[0] or box[3] <= box[1]:
            box = (0, 0, img_w, img_h)
        return image.crop(box)

    def _segmentation_item(self, sample) -> tuple:
        image_path, annotations = sample
        image = self._load_image(image_path)
        if self.max_source_size:
            image, annotations = _prescale(image, annotations, self.max_source_size)
        if self.augment is not None:
            image, annotations = apply_segmentation_augmentation(image, annotations, self._rng, self.augment)
        if self.return_raw:
            return image, _polygons(annotations), [a.cls for a in annotations]
        if self.transform is None:
            raise RuntimeError(
                "UnifiedCoinDataset(segmentation) requires a SegmentationTransform "
                "(pass transform=build_segmentation_transforms(img_size))."
            )
        return self.transform(image, _polygons(annotations), [a.cls for a in annotations])

    def _synthetic_item(self):
        if self.task == "classification":
            image, cls, bbox = self.synthetic.generate_single(self._rng)
            target = CoinAnnotation(bbox=bbox, cls=cls)
            if self.max_source_size:
                image, annotations = _prescale(image, [target], self.max_source_size)
                target = annotations[0]
            if self.augment is not None:
                crop, cls = apply_classification_augmentation(image, [target], target, self._rng, self.augment)
            else:
                crop = self._tight_crop(image, target.bbox)
            if self.return_raw:
                return crop, cls
            if self.transform is not None:
                crop = self.transform(crop)
            return crop, cls
        image, annotations = self.synthetic.generate_multi(self._rng)
        if self.max_source_size:
            image, annotations = _prescale(image, annotations, self.max_source_size)
        if self.augment is not None:
            image, annotations = apply_segmentation_augmentation(image, annotations, self._rng, self.augment)
        if self.return_raw:
            return image, _polygons(annotations), [a.cls for a in annotations]
        if self.transform is None:
            raise RuntimeError(
                "UnifiedCoinDataset(segmentation) requires a SegmentationTransform."
            )
        return self.transform(image, _polygons(annotations), [a.cls for a in annotations])


class UnifiedSingleCoinDataset(UnifiedCoinDataset):
    """Unified single-coin classification dataset (task fixed to ``classification``).

    A convenience subclass of :class:`UnifiedCoinDataset` for the registry and the
    CLI, so the task never has to be passed explicitly.
    """

    def __init__(
        self,
        root,
        transform=None,
        limit: int | None = None,
        *,
        split: str | None = None,
        seed: int = 0,
        test_split: float = 0.2,
        val_split: float = 0.2,
        augment: AugmentationConfig | None = None,
        context_crop: bool = True,
        pad: float = 0.0,
        min_size: int = 1,
        synthetic: SyntheticConfig | None = None,
        synthetic_prob: float = 0.0,
        synthetic_ratio: float = 0.0,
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
            augment=augment,
            context_crop=context_crop,
            pad=pad,
            min_size=min_size,
            synthetic=synthetic,
            synthetic_prob=synthetic_prob,
            synthetic_ratio=synthetic_ratio,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )


class UnifiedSegmentationDataset(UnifiedCoinDataset):
    """Unified multi-coin segmentation dataset (task fixed to ``segmentation``).

    A convenience subclass of :class:`UnifiedCoinDataset` for the registry and the
    CLI, so the task never has to be passed explicitly.
    """

    def __init__(
        self,
        root,
        transform=None,
        limit: int | None = None,
        *,
        split: str | None = None,
        seed: int = 0,
        test_split: float = 0.2,
        val_split: float = 0.2,
        augment: AugmentationConfig | None = None,
        min_size: int = 1,
        synthetic: SyntheticConfig | None = None,
        synthetic_prob: float = 0.0,
        synthetic_ratio: float = 0.0,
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
            augment=augment,
            min_size=min_size,
            synthetic=synthetic,
            synthetic_prob=synthetic_prob,
            synthetic_ratio=synthetic_ratio,
            return_raw=return_raw,
            max_source_size=max_source_size,
        )
