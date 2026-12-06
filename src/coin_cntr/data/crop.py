"""Cut a multi-coin YOLO dataset into single-coin crops.

For every bounding box in every YOLO label file, the corresponding region of
the source image is cropped into its own image and written with a single-line
YOLO label, so the output contains exactly one coin per image. The output label
is computed relative to the crop, so it stays correct even if padding is added.

This is used both by the ``coin_cntr crop`` CLI subcommand and, on demand, by
:class:`coin_cntr.data.single_coin.SingleCoinDataset`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from coin_cntr.data.images import image_size, open_image

#: Image extensions we treat as a source image for a given label stem.
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_label_line(line: str) -> tuple[int, float, float, float, float]:
    """Parse a YOLO label line: ``class cx cy w h`` (all normalized 0..1)."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 values, got {len(parts)}: {line!r}")
    cls, cx, cy, w, h = parts
    return int(cls), float(cx), float(cy), float(w), float(h)


def bbox_to_pixels(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Convert a normalized YOLO bbox to pixel coords ``(x1, y1, x2, y2)``."""
    x_c = cx * img_w
    y_c = cy * img_h
    bw = w * img_w
    bh = h * img_h
    return x_c - bw / 2, y_c - bh / 2, x_c + bw / 2, y_c + bh / 2


def clamp(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Clamp a pixel bbox to the image boundaries."""
    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))
    return x1, y1, x2, y2


@dataclass
class CropSummary:
    """Result counts from a :func:`crop_dataset` run."""

    crops: int = 0
    skipped_small: int = 0
    missing_image: int = 0
    parse_errors: int = 0
    skipped_existing: int = 0

    def __str__(self) -> str:
        lines = [f"Wrote {self.crops} single-coin crops."]
        if self.skipped_existing:
            lines.append(f"Skipped {self.skipped_existing} existing crops.")
        if self.skipped_small:
            lines.append(f"Skipped {self.skipped_small} crops (too small).")
        if self.missing_image:
            lines.append(f"Skipped {self.missing_image} entries (no matching image).")
        if self.parse_errors:
            lines.append(f"Skipped {self.parse_errors} entries (bad label format).")
        return "\n".join(lines)


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


def crop_dataset(
    source_dir: Path,
    out_dir: Path,
    pad: float = 0.0,
    min_size: int = 1,
    overwrite: bool = False,
) -> CropSummary:
    """Cut every coin in ``source_dir`` into a single-coin crop in ``out_dir``.

    Parameters
    ----------
    source_dir:
        Dataset directory containing ``images/`` and ``labels/`` (YOLO format).
    out_dir:
        Destination directory; ``out_dir/images`` and ``out_dir/labels`` are
        created if missing.
    pad:
        Padding around each bounding box as a fraction of the box size
        (e.g. ``0.05`` adds 5% on each side). Default 0 (tight crop).
    min_size:
        Skip crops whose width or height falls below this many pixels.
    overwrite:
        Overwrite existing output crops instead of skipping them.

    Returns a :class:`CropSummary` with the counts of written/skipped crops.
    """
    source_dir = Path(source_dir).resolve()
    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"
    out_images_dir = Path(out_dir).resolve() / "images"
    out_labels_dir = Path(out_dir).resolve() / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"expected 'images' and 'labels' directories under {source_dir}")

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise ValueError(f"no label files found in {labels_dir}")

    summary = CropSummary()

    for label_path in label_files:
        stem = label_path.stem  # e.g. "001"
        image_path = _find_image(images_dir, stem)
        if image_path is None:
            summary.missing_image += 1
            continue

        try:
            # EXIF-orient the image and use the oriented size so the YOLO boxes
            # (annotated in the display space) map onto the correct pixels.
            img_w, img_h = image_size(image_path)
            img = open_image(image_path)
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not open {image_path}: {exc}")
            continue

        try:
            raw_lines = label_path.read_text().splitlines()
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not read {label_path}: {exc}")
            continue

        for idx, line in enumerate(raw_lines):
            line = line.strip()
            if not line:
                continue
            try:
                cls, cx, cy, w, h = parse_label_line(line)
            except ValueError as exc:
                print(f"warning: bad label in {label_path.name} line {idx + 1}: {exc}")
                summary.parse_errors += 1
                continue

            x1, y1, x2, y2 = bbox_to_pixels(cx, cy, w, h, img_w, img_h)
            # Original object box, clamped to the image boundaries.
            ox1, oy1, ox2, oy2 = clamp(x1, y1, x2, y2, img_w, img_h)

            # Optional padding around the box (fraction of the box size).
            if pad > 0:
                pad_x = pad * (x2 - x1)
                pad_y = pad * (y2 - y1)
                x1 -= pad_x
                y1 -= pad_y
                x2 += pad_x
                y2 += pad_y

            # Crop box (padded, clamped to image boundaries).
            x1, y1, x2, y2 = clamp(x1, y1, x2, y2, img_w, img_h)

            crop_w = x2 - x1
            crop_h = y2 - y1
            if crop_w < min_size or crop_h < min_size:
                summary.skipped_small += 1
                continue

            # Integer crop box (left, upper, right, lower).
            box = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            if box[2] <= box[0] or box[3] <= box[1]:
                summary.skipped_small += 1
                continue

            crop = img.crop(box)

            # Label relative to the crop: the original object box, clamped to the
            # crop, expressed in the crop's coordinate system.
            obj_x1 = max(ox1, x1) - x1
            obj_y1 = max(oy1, y1) - y1
            obj_x2 = min(ox2, x2) - x1
            obj_y2 = min(oy2, y2) - y1
            crop_w_f = x2 - x1
            crop_h_f = y2 - y1
            cx_rel = (obj_x1 + obj_x2) / 2 / crop_w_f
            cy_rel = (obj_y1 + obj_y2) / 2 / crop_h_f
            w_rel = (obj_x2 - obj_x1) / crop_w_f
            h_rel = (obj_y2 - obj_y1) / crop_h_f
            # Guard against floating-point drift outside [0, 1].
            cx_rel = min(1.0, max(0.0, cx_rel))
            cy_rel = min(1.0, max(0.0, cy_rel))
            w_rel = min(1.0, max(0.0, w_rel))
            h_rel = min(1.0, max(0.0, h_rel))

            new_stem = f"{stem}_{idx}"
            out_image_path = out_images_dir / f"{new_stem}{image_path.suffix.lower()}"
            out_label_path = out_labels_dir / f"{new_stem}.txt"

            if out_image_path.exists() and not overwrite:
                summary.skipped_existing += 1
                continue

            crop.save(out_image_path)
            out_label_path.write_text(
                f"{cls} {cx_rel:.6f} {cy_rel:.6f} {w_rel:.6f} {h_rel:.6f}\n"
            )
            summary.crops += 1

    return summary
