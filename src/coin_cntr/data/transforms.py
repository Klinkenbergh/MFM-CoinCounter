"""Image preprocessing shared by the coin datasets.

Most vision backbones expect an ImageNet-normalized ``[3, H, W]`` float tensor.
"""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
