"""Image preprocessing shared by the coin datasets.

Most vision backbones expect an ImageNet-normalized ``[3, H, W]`` float tensor.
The classification transform (:func:`build_transforms`) resizes + normalizes a
single image. The segmentation transform (:class:`SegmentationTransform`)
additionally produces a **patch-grid label map** for patch-level classification
with a ViT backbone (see :mod:`coin_cntr.data.multi_coin`).
"""

from __future__ import annotations

from PIL import Image, ImageDraw
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: DINOv3 ViT-B/16 uses a 16x16 patch (timm ``vit_base_patch16_dinov3``).
DINOV3_PATCH_SIZE = 16


def build_transforms(img_size: int) -> transforms.Compose:
    """Build the resize + normalize transform used by most backbones."""
    return transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SegmentationTransform:
    """Resize an image and produce a patch-grid class-label map.

    For a ViT backbone, the model classifies every patch of the image. This
    transform therefore returns the ImageNet-normalized image tensor *and* a
    ``[grid, grid]`` integer label map, where ``grid = img_size // patch_size``
    and each cell holds the coin denomination covering that patch (or ``0`` for
    background).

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
        self._image_transform = transforms.Compose(
            [
                transforms.Resize(
                    (img_size, img_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __call__(
        self,
        image: Image.Image,
        polygons: list[list[tuple[float, float]]],
        classes: list[int],
    ) -> tuple[Tensor, Tensor]:
        """Return ``(image_tensor [3, img_size, img_size], labels [grid, grid])``.

        ``polygons`` is a list of four ``(x, y)`` corner points per coin (in the
        original image's pixel coordinates); ``classes`` are the corresponding
        denomination indices (``0..num_classes-1``).
        """
        image = image.convert("RGB")
        w, h = image.size

        # --- Build a full-resolution class mask, then majority-pool to the grid.
        mask = np.zeros((self.img_size, self.img_size), dtype=np.int64)
        mask_img = Image.fromarray(mask.astype(np.uint8))
        draw = ImageDraw.Draw(mask_img)
        for poly, cls in zip(polygons, classes):
            scaled = [(x * self.img_size / w, y * self.img_size / h) for x, y in poly]
            draw.polygon(scaled, fill=int(cls) + 1)
        mask = torch.from_numpy(np.asarray(mask_img, dtype=np.int64))  # [img, img]

        one_hot = F.one_hot(mask, num_classes=self.num_classes + 1)  # [img, img, C]
        one_hot = one_hot.permute(2, 0, 1).float().unsqueeze(0)  # [1, C, img, img]
        pooled = F.avg_pool2d(
            one_hot, kernel_size=self.patch_size, stride=self.patch_size
        )  # [1, C, grid, grid]
        labels = pooled.squeeze(0).argmax(dim=0).long()  # [grid, grid]

        image_tensor = self._image_transform(image)
        return image_tensor, labels


def build_segmentation_transforms(
    img_size: int, patch_size: int = DINOV3_PATCH_SIZE, num_classes: int = 8
) -> SegmentationTransform:
    """Build a :class:`SegmentationTransform` for the given input resolution."""
    return SegmentationTransform(img_size, patch_size=patch_size, num_classes=num_classes)
