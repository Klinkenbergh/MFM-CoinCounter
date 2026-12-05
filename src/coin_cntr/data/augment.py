"""Configurable data augmentation for coin images.

Augmentation is applied at the **image + annotation** level, before the task
specific step (crop for single-coin, label-map build for segmentation). Keeping
it here (rather than in the dataset) means the augmentations are shared across
tasks and easy to tweak: change :class:`AugmentationConfig` and the pipeline
follows.

Provided augmentations
----------------------
* **Rotation** — random multiples of 90 degrees (coins are roughly circular, so
  the class label is unchanged).
* **Color** — brightness / contrast / saturation / hue jitter (simulates
  warm/cold lighting and different table lighting).
* **Context crop** — for single-coin, cut a larger region that fully contains the
  target coin's bounding box and does **not** intersect any other coin's box, so
  the coin does not always fill the frame.

The context-crop sampler returns a *square* region (so the coin is not distorted
after resizing) that contains the target and avoids every other coin.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from PIL import Image
from torchvision import transforms

from coin_cntr.data.annotations import CoinAnnotation


@dataclass
class AugmentationConfig:
    """Toggles and ranges for the augmentation pipeline.

    Every probability is applied independently per sample. Ranges are (min, max)
    tuples sampled uniformly.
    """

    #: Probability of rotating by a random multiple of 90 degrees.
    rotation_prob: float = 0.5
    #: Probability of applying the color jitter.
    color_prob: float = 0.5
    brightness: tuple[float, float] = (0.8, 1.2)
    contrast: tuple[float, float] = (0.8, 1.2)
    saturation: tuple[float, float] = (0.8, 1.2)
    #: Hue shift in [-0.5, 0.5]. Negative shifts toward warm (red/orange),
    #: positive toward cold (blue). A small range is enough to simulate lighting.
    hue: tuple[float, float] = (-0.05, 0.05)

    #: If True, single-coin samples use a context crop that contains the target
    #: coin and avoids the other coins, instead of a tight bounding-box crop.
    context_crop: bool = True
    #: Probability of using a context crop (vs. the tight bbox crop).
    context_crop_prob: float = 0.5
    #: Multiplier range of the coin's diagonal for the context crop side length.
    context_scale_range: tuple[float, float] = (1.5, 3.0)

    def with_overrides(self, **kwargs) -> "AugmentationConfig":
        """Return a copy with the given fields overridden."""
        data = {
            "rotation_prob": self.rotation_prob,
            "color_prob": self.color_prob,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "hue": self.hue,
            "context_crop": self.context_crop,
            "context_crop_prob": self.context_crop_prob,
            "context_scale_range": self.context_scale_range,
        }
        data.update(kwargs)
        return AugmentationConfig(**data)


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------

#: Continuous edge-coordinate transforms for PIL's counter-clockwise rotations.
def _rotate_point(x: float, y: float, img_w: int, img_h: int, k: int) -> tuple[float, float]:
    """Rotate a point by ``k * 90`` degrees counter-clockwise (edge coords)."""
    for _ in range(k % 4):
        x, y = y, img_w - x
        img_w, img_h = img_h, img_w
    return x, y


def rotate_box(
    bbox: tuple[float, float, float, float], img_w: int, img_h: int, k: int
) -> tuple[float, float, float, float]:
    """Rotate an axis-aligned box by ``k * 90`` degrees counter-clockwise."""
    x1, y1, x2, y2 = bbox
    corners = [(x1, y1), (x1, y2), (x2, y1), (x2, y2)]
    rotated = [_rotate_point(x, y, img_w, img_h, k) for x, y in corners]
    xs = [c[0] for c in rotated]
    ys = [c[1] for c in rotated]
    return min(xs), min(ys), max(xs), max(ys)


def rotate_image(image: Image.Image, k: int) -> Image.Image:
    """Rotate an image by ``k * 90`` degrees counter-clockwise."""
    transposes = [
        None,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
    ]
    op = transposes[k % 4]
    return image if op is None else image.transpose(op)


# ---------------------------------------------------------------------------
# Color
# ---------------------------------------------------------------------------

def _sample_range(rng: random.Random, rng_range: tuple[float, float]) -> float:
    return rng.uniform(rng_range[0], rng_range[1])


def color_jitter(image: Image.Image, rng: random.Random, config: AugmentationConfig) -> Image.Image:
    """Apply brightness/contrast/saturation/hue jitter to a PIL image.

    The config ranges are passed straight to :class:`torchvision.transforms.ColorJitter`,
    which samples each parameter uniformly. Hue may be a negative range (warm/cold
    lighting) — that is allowed here because it is a tuple, not a single number.
    """
    t = transforms.ColorJitter(
        brightness=config.brightness,
        contrast=config.contrast,
        saturation=config.saturation,
        hue=config.hue,
    )
    return t(image)


# ---------------------------------------------------------------------------
# Context crop
# ---------------------------------------------------------------------------

def _rects_intersect(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def sample_context_crop(
    target: tuple[float, float, float, float],
    others: list[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    rng: random.Random,
    config: AugmentationConfig,
) -> tuple[float, float, float, float]:
    """Sample a square crop containing ``target`` and avoiding every ``others`` box.

    Returns ``(x1, y1, x2, y2)`` in pixel coordinates. The crop is square so the
    coin is not distorted after resizing. If no valid crop is found (e.g. coins
    are densely packed), the tight target box is returned.
    """
    tx1, ty1, tx2, ty2 = target
    coin_w = tx2 - tx1
    coin_h = ty2 - ty1
    coin_diag = math.hypot(coin_w, coin_h)

    lo_scale, hi_scale = config.context_scale_range
    best = target
    best_area = coin_w * coin_h

    for _ in range(60):
        scale = rng.uniform(lo_scale, hi_scale)
        size = scale * coin_diag
        half = size / 2
        if size > img_w or size > img_h:
            continue
        # The square [cx-half, cx+half] x [cy-half, cy+half] must contain the
        # target and stay inside the image.
        cx_lo = max(tx2 - half, half)
        cx_hi = min(tx1 + half, img_w - half)
        cy_lo = max(ty2 - half, half)
        cy_hi = min(ty1 + half, img_h - half)
        if cx_lo > cx_hi or cy_lo > cy_hi:
            continue
        cx = rng.uniform(cx_lo, cx_hi)
        cy = rng.uniform(cy_lo, cy_hi)
        crop = (cx - half, cy - half, cx + half, cy + half)
        if all(not _rects_intersect(crop, other) for other in others):
            area = size * size
            if area > best_area:
                best = crop
                best_area = area

    return best


def clamp_box(
    bbox: tuple[float, float, float, float], img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Clamp a box to the image boundaries."""
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))
    return x1, y1, x2, y2


def apply_classification_augmentation(
    image: Image.Image,
    annotations: list[CoinAnnotation],
    target: CoinAnnotation,
    rng: random.Random,
    config: AugmentationConfig,
) -> tuple[Image.Image, int]:
    """Augment a source image and return a single-coin crop + its class.

    Steps:
    1. Choose a crop: either a context crop (contains ``target``, avoids the
       other coins) or the target's tight bounding box.
    2. Optionally rotate the crop by a multiple of 90 degrees.
    3. Optionally apply color jitter.

    Returns ``(crop, target.cls)``.
    """
    img_w, img_h = image.size
    others = [a.bbox for a in annotations if a is not target]

    if config.context_crop and rng.random() < config.context_crop_prob:
        box = sample_context_crop(target.bbox, others, img_w, img_h, rng, config)
    else:
        box = target.bbox
    box = clamp_box(box, img_w, img_h)

    box = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
    if box[2] <= box[0] or box[3] <= box[1]:
        box = (0, 0, img_w, img_h)
    crop = image.crop(box)

    if rng.random() < config.rotation_prob:
        k = rng.randint(0, 3)
        crop = rotate_image(crop, k)
    if rng.random() < config.color_prob:
        crop = color_jitter(crop, rng, config)

    return crop, target.cls


def apply_segmentation_augmentation(
    image: Image.Image,
    annotations: list[CoinAnnotation],
    rng: random.Random,
    config: AugmentationConfig,
) -> tuple[Image.Image, list[CoinAnnotation]]:
    """Augment a full image + its annotations for the segmentation task.

    Rotation is applied to the image **and** the annotation boxes together so the
    patch label map stays consistent. Color jitter is applied to the image only.
    """
    img_w, img_h = image.size
    k = 0
    if rng.random() < config.rotation_prob:
        k = rng.randint(0, 3)
        image = rotate_image(image, k)

    rotated_annotations = annotations
    if k:
        rotated_annotations = [
            CoinAnnotation(bbox=rotate_box(a.bbox, img_w, img_h, k), cls=a.cls) for a in annotations
        ]

    if rng.random() < config.color_prob:
        image = color_jitter(image, rng, config)

    return image, rotated_annotations
