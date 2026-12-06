"""Image preprocessing shared by the coin datasets.

Most vision backbones expect an ImageNet-normalized ``[3, H, W]`` float tensor.
The classification transform (:func:`build_transforms`) resizes + normalizes a
single image. The segmentation transform (:class:`SegmentationTransform`)
additionally produces a **patch-grid label map** for patch-level classification
with a ViT backbone (see :mod:`coin_cntr.data.multi_coin`).

Both transforms preserve the image's **aspect ratio** and **edge-pad** the
shorter side to a square, so the image is never distorted. They also support a
dynamic target resolution (sampled per batch during training) via
:func:`make_dynamic_collate`.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: DINOv3 ViT uses a 16x16 patch (``vit_*_patch16_dinov3``).
DINOV3_PATCH_SIZE = 16


# ---------------------------------------------------------------------------
# Aspect-preserving resize + edge padding
# ---------------------------------------------------------------------------

def _fit_geometry(w: int, h: int, target_side: int) -> tuple[float, int, int, int, int, int, int]:
    """Return ``(scale, nw, nh, left, top, right, bottom)`` for aspect-fit + pad.

    ``scale`` scales the image's longest side to ``target_side``; the image is
    resized to ``(nw, nh)`` and centered inside a ``target_side``^2 canvas, so
    the leftover is split between ``left``/``right`` and ``top``/``bottom``.
    """
    scale = min(target_side / w, target_side / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    left = (target_side - nw) // 2
    top = (target_side - nh) // 2
    right = target_side - nw - left
    bottom = target_side - nh - top
    return scale, nw, nh, left, top, right, bottom


def resize_pad_to_tensor(
    image: Image.Image,
    target_side: int,
    interpolation: int = Image.BILINEAR,
) -> Tensor:
    """Resize ``image`` (aspect preserved), edge-pad to a square, and normalize.

    Returns an ImageNet-normalized ``[3, target_side, target_side]`` float
    tensor. The shorter side is padded by **replicating the border pixels** (so
    no constant/grey bars appear), which is what the coin preprocessing wants.
    """
    image = image.convert("RGB")
    w, h = image.size
    _, nw, nh, left, top, right, bottom = _fit_geometry(w, h, target_side)
    resized = image.resize((nw, nh), interpolation)
    tensor = TF.to_tensor(resized)  # [3, nh, nw]
    tensor = F.pad(tensor, (left, right, top, bottom), mode="replicate")  # [3, S, S]
    return TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


def _seg_label_map(
    image: Image.Image,
    polygons: list[list[tuple[float, float]]],
    classes: list[int],
    target_side: int,
    patch_size: int,
    num_classes: int,
) -> Tensor:
    """Build a ``[grid, grid]`` patch-grid label map for a given target size.

    The polygons are given in the **original** image pixel coordinates. They are
    mapped through the same aspect-fit + pad geometry used by
    :func:`resize_pad_to_tensor`, rasterized at ``target_side`` resolution, then
    majority-pooled to the ``target_side // patch_size`` grid.
    """
    w, h = image.size
    scale, _, _, left, top, _, _ = _fit_geometry(w, h, target_side)

    mask = np.zeros((target_side, target_side), dtype=np.int64)
    mask_img = Image.fromarray(mask.astype(np.uint8))
    draw = ImageDraw.Draw(mask_img)
    for poly, cls in zip(polygons, classes):
        scaled = [(x * scale + left, y * scale + top) for x, y in poly]
        draw.polygon(scaled, fill=int(cls) + 1)
    mask = torch.from_numpy(np.asarray(mask_img, dtype=np.int64))  # [S, S]

    one_hot = F.one_hot(mask, num_classes=num_classes + 1)  # [S, S, C]
    one_hot = one_hot.permute(2, 0, 1).float().unsqueeze(0)  # [1, C, S, S]
    pooled = F.avg_pool2d(one_hot, kernel_size=patch_size, stride=patch_size)
    return pooled.squeeze(0).argmax(dim=0).long()  # [grid, grid]


def build_transforms(img_size: int) -> callable:
    """Build an aspect-preserving resize + edge-pad + normalize transform.

    Returns a callable ``image -> [3, img_size, img_size]`` float tensor.
    """
    return lambda image: resize_pad_to_tensor(image, img_size)


class SegmentationTransform:
    """Resize an image and produce a patch-grid class-label map.

    For a ViT backbone, the model classifies every patch of the image. This
    transform therefore returns the ImageNet-normalized image tensor *and* a
    ``[grid, grid]`` integer label map, where ``grid = img_size // patch_size``
    and each cell holds the coin denomination covering that patch (or ``0`` for
    background).

    The image is resized preserving its aspect ratio and edge-padded to a
    ``img_size``^2 square (never distorted).

    Parameters
    ----------
    img_size:
        Input resolution (width == height). Must be divisible by ``patch_size``.
    patch_size:
        Backbone patch size (``16`` for DINOv3 ViT-B/16).
    num_classes:
        Number of coin denominations. The label space is ``num_classes + 1``
        (``0`` = background, ``1..num_classes`` = denominations in ``CLASS_NAMES``
        order).
    """

    def __init__(self, img_size: int, patch_size: int = DINOV3_PATCH_SIZE, num_classes: int = 8):
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
            )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_classes = num_classes

    def __call__(
        self,
        image: Image.Image,
        polygons: list[list[tuple[float, float]]],
        classes: list[int],
    ) -> tuple[Tensor, Tensor]:
        """Return ``(image_tensor [3, img_size, img_size], labels [grid, grid])``."""
        image = image.convert("RGB")
        image_tensor = resize_pad_to_tensor(image, self.img_size)
        labels = _seg_label_map(
            image, polygons, classes, self.img_size, self.patch_size, self.num_classes
        )
        return image_tensor, labels


def build_segmentation_transforms(
    img_size: int, patch_size: int = DINOV3_PATCH_SIZE, num_classes: int = 8
) -> SegmentationTransform:
    """Build a :class:`SegmentationTransform` for the given input resolution."""
    return SegmentationTransform(img_size, patch_size=patch_size, num_classes=num_classes)


# ---------------------------------------------------------------------------
# Dynamic per-batch sizing
# ---------------------------------------------------------------------------

def _round_to_multiple(value: int, patch_size: int, round_up: bool) -> int:
    """Round ``value`` to the nearest multiple of ``patch_size``."""
    if value % patch_size == 0:
        return value
    if round_up:
        return ((value // patch_size) + 1) * patch_size
    return (value // patch_size) * patch_size


def sample_dynamic_size(min_size: int, max_size: int, patch_size: int, rng: random.Random) -> int:
    """Sample a target side (a multiple of ``patch_size``) in ``[min, max]``."""
    lo = _round_to_multiple(min_size, patch_size, round_up=True)
    hi = _round_to_multiple(max_size, patch_size, round_up=False)
    if hi < lo:
        hi = lo
    return lo + rng.randrange((hi - lo) // patch_size + 1) * patch_size


def make_dynamic_collate(
    task: str,
    patch_size: int = DINOV3_PATCH_SIZE,
    num_classes: int = 8,
    min_size: int = 224,
    max_size: int = 512,
    seed: int = 0,
) -> callable:
    """Return a ``collate_fn`` that resizes a batch of raw items to a common size.

    Every sample in a batch must share one spatial size so the DataLoader can
    stack them into a single tensor. This collate picks a random target size per
    batch (a multiple of ``patch_size``) and resizes + edge-pads + normalizes
    every image to it, so the model sees a variety of resolutions during
    training.

    The dataset must yield **raw** samples (not yet resized):
    ``(PIL.Image, label)`` for ``task="classification"`` or
    ``(PIL.Image, polygons, classes)`` for ``task="segmentation"`` (polygons in
    original pixel coordinates).
    """
    rng = random.Random(seed)

    def collate(batch):
        target = sample_dynamic_size(min_size, max_size, patch_size, rng)
        if task == "segmentation":
            images = [resize_pad_to_tensor(img, target) for img, _, _ in batch]
            labels = [
                _seg_label_map(img, polys, classes, target, patch_size, num_classes)
                for img, polys, classes in batch
            ]
            return torch.stack(images), torch.stack(labels)
        images = [resize_pad_to_tensor(img, target) for img, _ in batch]
        labels = [cls for _, cls in batch]
        return torch.stack(images), torch.tensor(labels, dtype=torch.long)

    return collate
