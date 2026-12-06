"""Read the three on-disk dataset formats into :class:`ImageRecord` lists.

Every dataset is normalized to the same in-memory representation
(:class:`ImageRecord`), so the rest of the pipeline is format-agnostic. The
supported formats are:

* **raw-yolo** — ``images/`` (or ``raw-images/``) + ``labels/``, one line per coin
  ``class cx cy w h`` (normalized). No split folders; the split is derived
  deterministically at the *image* level (see :mod:`coin_cntr.data.split`).
* **roboflow-obb** — ``train/``/``valid/``/``test/`` folders, each with
  ``images/`` + ``labelTxt/``; each label line is four pixel corner points plus a
  denomination in cents. The split is the folder the image lives in.
* **crop** — a pre-cut single-coin directory (one line per label file). The split
  is derived deterministically from the image stems, exactly like raw-yolo.

The canonical class index is ``0..7`` in :data:`CLASS_NAMES` order. For raw-yolo
and crop the label's first field is already that index; for roboflow-obb the
denomination (cents) is mapped through :data:`DENOM_TO_INDEX`.
"""

from __future__ import annotations

from pathlib import Path

from coin_cntr.data.annotations import (
    DENOM_TO_INDEX,
    CoinAnnotation,
    DatasetInfo,
    ImageRecord,
    load_dataset_info,
)
from coin_cntr.data.images import image_size
from coin_cntr.data.split import partition_stems

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_RAW_SPLITS = ("train", "val", "test")

#: Roboflow OBB folders are named ``train/valid/test``; the canonical split name
#: used everywhere else is ``train/val/test``.
_OBB_SPLIT_ALIASES = {"val": "valid", "train": "train", "test": "test"}


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in _IMAGE_SUFFIXES:
            return candidate
    return None


def _label_stems(labels_dir: Path, extension: str) -> list[str]:
    return sorted(lf.stem for lf in labels_dir.glob(f"*{extension}"))


def _image_size(image_path: Path) -> tuple[int, int]:
    # EXIF-oriented size: annotation boxes live in the display space, so the
    # size used to map normalized coords to pixels must match that orientation.
    return image_size(image_path)


def _raw_partition(
    info: DatasetInfo, root: Path, split: str | None, seed: int, test_split: float, val_split: float
) -> dict[str, set[str]]:
    """Return ``{split: {stems}}`` for a raw/crop dataset.

    When ``split`` is a concrete split, only that entry is populated; otherwise
    all three are populated so each record can carry its assigned split.
    """
    labels_dir = root / info.label_dir
    stems = _label_stems(labels_dir, info.label_file_extension)
    parts = partition_stems(stems, seed, test_split, val_split)
    if split in _RAW_SPLITS:
        return {split: set(parts[split])}
    return {name: set(stems_for_split) for name, stems_for_split in parts.items()}


def _read_raw_yolo(
    root: Path, info: DatasetInfo, split: str | None, seed: int, test_split: float, val_split: float
) -> list[ImageRecord]:
    images_dir = root / info.image_dir
    labels_dir = root / info.label_dir
    partition = _raw_partition(info, root, split, seed, test_split, val_split)
    # Map stem -> its assigned split for records.
    stem_to_split = {stem: s for s, stems in partition.items() for stem in stems}

    records: list[ImageRecord] = []
    for stem in sorted(stem_to_split):
        image_path = _find_image(images_dir, stem)
        if image_path is None:
            continue
        label_path = labels_dir / f"{stem}{info.label_file_extension}"
        if not label_path.is_file():
            continue
        img_w, img_h = _image_size(image_path)
        annotations: list[CoinAnnotation] = []
        for line in label_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls = int(parts[0])
                cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except ValueError:
                continue
            if cls < 0 or cls >= info.num_classes:
                continue
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            annotations.append(CoinAnnotation(bbox=(x1, y1, x2, y2), cls=cls))
        if annotations:
            records.append(
                ImageRecord(
                    image_path=image_path,
                    split=stem_to_split[stem],
                    annotations=annotations,
                    image_size=(img_w, img_h),
                )
            )
    return records


def _read_crop(
    root: Path, info: DatasetInfo, split: str | None, seed: int, test_split: float, val_split: float
) -> list[ImageRecord]:
    images_dir = root / info.image_dir
    labels_dir = root / info.label_dir
    partition = _raw_partition(info, root, split, seed, test_split, val_split)
    stem_to_split = {stem: s for s, stems in partition.items() for stem in stems}

    records: list[ImageRecord] = []
    for stem in sorted(stem_to_split):
        image_path = _find_image(images_dir, stem)
        if image_path is None:
            continue
        label_path = labels_dir / f"{stem}{info.label_file_extension}"
        if not label_path.is_file():
            continue
        text = label_path.read_text().strip()
        if not text:
            continue
        parts = text.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(parts[0])
        except ValueError:
            continue
        img_w, img_h = _image_size(image_path)
        annotations = [CoinAnnotation(bbox=(0.0, 0.0, float(img_w), float(img_h)), cls=cls)]
        records.append(
            ImageRecord(
                image_path=image_path,
                split=stem_to_split[stem],
                annotations=annotations,
                image_size=(img_w, img_h),
            )
        )
    return records


def _read_roboflow_obb(
    root: Path, info: DatasetInfo, split: str | None, seed: int, test_split: float, val_split: float
) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    # ``split`` selects a folder; ``None`` means read every split folder. Map the
    # canonical ``val`` onto the ``valid`` folder name.
    folder = _OBB_SPLIT_ALIASES.get(split, split) if split is not None else None
    folder_splits = (folder,) if folder in info.splits else info.splits
    for folder in folder_splits:
        images_dir = root / folder / info.image_dir
        labels_dir = root / folder / info.label_dir
        if not images_dir.is_dir() or not labels_dir.is_dir():
            continue
        for lf in sorted(labels_dir.glob(f"*{info.label_file_extension}")):
            stem = lf.stem
            image_path = _find_image(images_dir, stem)
            if image_path is None:
                continue
            img_w, img_h = _image_size(image_path)
            annotations: list[CoinAnnotation] = []
            for line in lf.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 10:
                    continue
                try:
                    xs = [float(parts[0]), float(parts[2]), float(parts[4]), float(parts[6])]
                    ys = [float(parts[1]), float(parts[3]), float(parts[5]), float(parts[7])]
                    denomination = int(float(parts[8]))
                except ValueError:
                    continue
                if denomination not in DENOM_TO_INDEX:
                    continue
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                annotations.append(CoinAnnotation(bbox=(x1, y1, x2, y2), cls=DENOM_TO_INDEX[denomination]))
            if annotations:
                records.append(
                    ImageRecord(image_path=image_path, split=folder, annotations=annotations, image_size=(img_w, img_h))
                )
    return records


def read_image_records(
    root: Path,
    split: str | None = None,
    seed: int = 0,
    test_split: float = 0.2,
    val_split: float = 0.2,
) -> list[ImageRecord]:
    """Read ``root`` into a list of :class:`ImageRecord`.

    Parameters
    ----------
    root:
        A dataset directory. The format is detected from ``description.json`` or
        inferred from the layout.
    split:
        Which split to return: ``"train"``, ``"val"``, ``"test"`` or ``None``
        (every image). For raw/crop datasets this selects a deterministic
        image-level split; for Roboflow OBB it selects the folder.
    seed, test_split, val_split:
        Deterministic split parameters for raw/crop datasets.
    """
    root = Path(root)
    info = load_dataset_info(root)

    if info.format == "roboflow-obb":
        return _read_roboflow_obb(root, info, split, seed, test_split, val_split)
    if info.format == "crop":
        return _read_crop(root, info, split, seed, test_split, val_split)
    return _read_raw_yolo(root, info, split, seed, test_split, val_split)
