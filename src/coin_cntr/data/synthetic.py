"""On-the-fly synthetic coin images.

Real coin crops are cut into **circular** templates (transparent outside the
coin) and composited onto table-background images from ``datasets/backgrounds/``.
This produces synthetic samples that look like coins on a table, useful for
single-coin and multi-coin training.

Templates are extracted once (per :class:`SyntheticGenerator` construction) from
the real annotated datasets; backgrounds are loaded lazily. Samples are generated
on the fly, so nothing is written to disk and the number of synthetic images is
unbounded.

* **Single-coin** — one coin is pasted at a random position; the label is its class.
  The background is cropped around the coin so it fills
  :attr:`SyntheticConfig.single_coin_fill` of the frame.
* **Multi-coin** — several non-overlapping coins are pasted; the annotations are
  the placed bounding boxes and classes. The background is cropped around the
  placed coins (plus :attr:`SyntheticConfig.multi_coin_margin`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw

from coin_cntr.data.annotations import CoinAnnotation, ImageRecord
from coin_cntr.data.augment import _rects_intersect

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SyntheticConfig:
    """Configuration for :class:`SyntheticGenerator`.

    Attributes
    ----------
    enabled:
        Whether synthetic samples are produced at all.
    backgrounds_dir:
        Directory of background (table) images.
    num_coins_range:
        For multi-coin, how many coins per synthetic image (inclusive range).
    scale_range:
        Coin side length as a fraction of the background's smaller dimension.
    template_roots:
        Dataset roots to extract coin templates from. Empty means use the roots
        the dataset is already reading.
    max_templates_per_class:
        Cap the number of coin templates kept per denomination (to bound memory).
    """

    enabled: bool = False
    backgrounds_dir: Path = Path("datasets/backgrounds")
    num_coins_range: tuple[int, int] = (1, 4)
    scale_range: tuple[float, float] = (0.12, 0.25)
    #: For single-coin synthetic images the background is cropped around the
    #: coin so the coin fills this fraction of the frame (the coin is otherwise
    #: tiny on the large 4000x3000 background tables).
    single_coin_fill: tuple[float, float] = (0.30, 0.50)
    #: Padding around the placed coins when cropping the background for multi-coin
    #: synthetic images (as a fraction of the coins' bounding-box size).
    multi_coin_margin: float = 0.25
    #: Max dimension of a loaded background. High-res backgrounds (e.g. the custom
    #: dataset's 4000x3000 table images) are downsampled to fit this, and only the
    #: downsampled image is kept in memory. Composition is scale-invariant (the
    #: coin size and the crop side both scale with the background's smaller
    #: dimension), so this only affects texture resolution, not how the image
    #: looks. 0 disables downsampling.
    background_max_size: int = 1024
    template_roots: list[Path] = field(default_factory=list)
    max_templates_per_class: int = 200


def _circular_cut(image: Image.Image, bbox: tuple[float, float, float, float]) -> Image.Image:
    """Cut a coin out of ``image`` as a square, transparent-outside template."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(image.width, int(round(x2)))
    y2 = min(image.height, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image.crop((x1, y1, x2, y2)).convert("RGBA")
    w, h = crop.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    crop = crop.crop((left, top, left + side, top + side))

    mask = Image.new("L", (side, side), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, side - 1, side - 1), fill=255)
    crop.putalpha(mask)
    return crop


def extract_coin_templates(
    records: list[ImageRecord], rng: random.Random, max_per_class: int = 200
) -> list[tuple[Image.Image, int]]:
    """Extract circular coin templates (``(RGBA image, class)``) from records."""
    per_class: dict[int, list[Image.Image]] = {}
    order: list[int] = []
    for rec in records:
        try:
            with Image.open(rec.image_path) as im:
                im = im.convert("RGB")
                for ann in rec.annotations:
                    template = _circular_cut(im, ann.bbox)
                    if template is None:
                        continue
                    if ann.cls not in per_class:
                        per_class[ann.cls] = []
                        order.append(ann.cls)
                    if len(per_class[ann.cls]) < max_per_class:
                        per_class[ann.cls].append(template)
        except OSError:
            continue
    templates: list[tuple[Image.Image, int]] = []
    for cls in order:
        for tmpl in per_class[cls]:
            templates.append((tmpl, cls))
    # Shuffle so sampling isn't biased by class order.
    rng.shuffle(templates)
    return templates


def _load_backgrounds(backgrounds_dir: Path, max_size: int = 1024) -> list[Image.Image]:
    """Load background (table) images, downsampled to ``max_size``.

    High-res backgrounds (e.g. the custom dataset's 4000x3000 tables) are reduced
    to fit within ``max_size`` on the longest side, and only the downsampled image
    is kept — the raw high-res buffer is released. Because the coin size and the
    crop side both scale with the background's smaller dimension, this preserves
    the synthetic composition while drastically cutting memory and per-sample
    copy/composite cost.

    ``max_size`` of 0 disables downsampling.
    """
    backgrounds_dir = Path(backgrounds_dir)
    backgrounds: list[Image.Image] = []
    if not backgrounds_dir.is_dir():
        return backgrounds
    for path in sorted(backgrounds_dir.iterdir()):
        if path.suffix.lower() in _IMAGE_SUFFIXES:
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    if max_size and max(im.size) > max_size:
                        im.thumbnail((max_size, max_size), Image.LANCZOS)
                    backgrounds.append(im.copy())
            except OSError:
                continue
    return backgrounds


class SyntheticGenerator:
    """Generate synthetic single- / multi-coin images from templates + backgrounds.

    Parameters
    ----------
    templates:
        List of ``(RGBA image, class)`` coin templates.
    backgrounds:
        List of background (table) images.
    config:
        :class:`SyntheticConfig`.
    """

    def __init__(self, templates: list[tuple[Image.Image, int]], backgrounds: list[Image.Image], config: SyntheticConfig):
        if not templates:
            raise ValueError("SyntheticGenerator requires at least one coin template")
        if not backgrounds:
            raise ValueError("SyntheticGenerator requires at least one background image")
        self.templates = templates
        self.backgrounds = backgrounds
        self.config = config

    @classmethod
    def from_records(cls, records: list[ImageRecord], config: SyntheticConfig, rng: random.Random) -> "SyntheticGenerator":
        """Build a generator by extracting templates from ``records``."""
        templates = extract_coin_templates(records, rng, config.max_templates_per_class)
        backgrounds = _load_backgrounds(config.backgrounds_dir, config.background_max_size)
        if not templates:
            raise ValueError("no coin templates could be extracted (empty annotated images?)")
        return cls(templates, backgrounds, config)

    def _pick_background(self, rng: random.Random) -> Image.Image:
        return rng.choice(self.backgrounds).copy()

    def _pick_scaled_template(self, rng: random.Random, bg_size: tuple[int, int]) -> tuple[Image.Image, int]:
        tmpl, cls = rng.choice(self.templates)
        side = max(1, int(round(rng.uniform(*self.config.scale_range) * min(bg_size))))
        scaled = tmpl.resize((side, side), Image.LANCZOS)
        return scaled, cls

    def generate_single(self, rng: random.Random) -> tuple[Image.Image, int, tuple[float, float, float, float]]:
        """Return ``(background_with_one_coin, class, coin_bbox)``.

        The background is cropped to a square region around the coin so the coin
        fills a target fraction (:attr:`SyntheticConfig.single_coin_fill`) of the
        frame, instead of being tiny on the large background table.
        """
        bg = self._pick_background(rng)
        tmpl, cls = self._pick_scaled_template(rng, bg.size)
        x = rng.randint(0, max(0, bg.width - tmpl.width))
        y = rng.randint(0, max(0, bg.height - tmpl.height))
        bg.paste(tmpl, (x, y), tmpl)

        # Crop a square around the coin so the coin fills `single_coin_fill`.
        cw, ch = tmpl.size
        fill = rng.uniform(*self.config.single_coin_fill)
        side = min(max(cw, ch) / fill, float(bg.width), float(bg.height))
        half = side / 2
        cx, cy = x + cw / 2, y + ch / 2
        x1 = max(0.0, min(cx - half, bg.width - side))
        y1 = max(0.0, min(cy - half, bg.height - side))
        x1, y1 = int(round(x1)), int(round(y1))
        crop = bg.crop((x1, y1, x1 + int(round(side)), y1 + int(round(side))))
        bbox = (float(x - x1), float(y - y1), float(x + cw - x1), float(y + ch - y1))
        return crop, cls, bbox

    def generate_multi(self, rng: random.Random) -> tuple[Image.Image, list[CoinAnnotation]]:
        """Return ``(background_with_several_nonoverlapping_coins, annotations)``.

        The background is cropped around the placed coins (plus a margin) so the
        coins fill more of the frame instead of being tiny on the large table.
        """
        bg = self._pick_background(rng)
        lo, hi = self.config.num_coins_range
        target = rng.randint(lo, hi)
        annotations: list[CoinAnnotation] = []
        placed: list[tuple[float, float, float, float]] = []
        attempts = 0
        while len(placed) < target and attempts < 100:
            attempts += 1
            tmpl, cls = self._pick_scaled_template(rng, bg.size)
            x = rng.randint(0, max(0, bg.width - tmpl.width))
            y = rng.randint(0, max(0, bg.height - tmpl.height))
            box = (float(x), float(y), float(x + tmpl.width), float(y + tmpl.height))
            if any(_rects_intersect(box, p) for p in placed):
                continue
            bg.paste(tmpl, (x, y), tmpl)
            placed.append(box)
            annotations.append(CoinAnnotation(bbox=box, cls=cls))
        if not annotations:
            bg, cls, bbox = self.generate_single(rng)
            return bg, [CoinAnnotation(bbox=bbox, cls=cls)]
        return self._crop_to_annotations(bg, annotations)

    def _crop_to_annotations(
        self, bg: Image.Image, annotations: list[CoinAnnotation]
    ) -> tuple[Image.Image, list[CoinAnnotation]]:
        """Crop ``bg`` to the coins' bounding box plus a margin, shifting the boxes."""
        xs = [a.bbox[0] for a in annotations] + [a.bbox[2] for a in annotations]
        ys = [a.bbox[1] for a in annotations] + [a.bbox[3] for a in annotations]
        ux1, uy1, ux2, uy2 = min(xs), min(ys), max(xs), max(ys)
        margin = self.config.multi_coin_margin * max(ux2 - ux1, uy2 - uy1)
        x1 = max(0.0, ux1 - margin)
        y1 = max(0.0, uy1 - margin)
        x2 = min(float(bg.width), ux2 + margin)
        y2 = min(float(bg.height), uy2 + margin)
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        crop = bg.crop((x1, y1, x2, y2))
        shifted = [
            CoinAnnotation(
                bbox=(a.bbox[0] - x1, a.bbox[1] - y1, a.bbox[2] - x1, a.bbox[3] - y1),
                cls=a.cls,
            )
            for a in annotations
        ]
        return crop, shifted