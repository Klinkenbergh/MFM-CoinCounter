"""Unified in-memory representation of a coin dataset.

Every dataset, regardless of its on-disk format, is normalized into a list of
:class:`ImageRecord` objects. Each record holds the path of one source image and
its annotations (:class:`CoinAnnotation`), where every annotation is an
axis-aligned pixel bounding box plus the **canonical** class index (``0..7`` in
:data:`CLASS_NAMES` order).

This is the single representation consumed by :mod:`coin_cntr.data.unified`.
The per-format readers (:mod:`coin_cntr.data.reader`) produce these records, so
the rest of the codebase never has to know about YOLO vs. Roboflow OBB vs. a
pre-cropped single-coin directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Canonical denomination order shared by every dataset: class index 0..7.
#: Verified against the source ``euro-coins-dataset`` images: 0=1c, 1=2c, 2=5c,
#: 3=10c, 4=20c, 5=50c, 6=100c (1EUR), 7=200c (2EUR).
CLASS_NAMES = ["1", "2", "5", "10", "20", "50", "100", "200"]

#: Denomination (cents) -> class index.
DENOM_TO_INDEX = {int(name): idx for idx, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class CoinAnnotation:
    """One coin in an image.

    Attributes
    ----------
    bbox:
        Axis-aligned bounding box ``(x1, y1, x2, y2)`` in **pixel**
        coordinates of the source image.
    cls:
        Canonical class index (``0..7`` in :data:`CLASS_NAMES` order).
    """

    bbox: tuple[float, float, float, float]
    cls: int


@dataclass
class ImageRecord:
    """One source image and every coin annotated in it.

    Attributes
    ----------
    image_path:
        Path to the source image.
    split:
        Which split the image belongs to: ``"train"``, ``"val"`` or ``"test"``.
    annotations:
        All coins in the image, in no particular order.
    image_size:
        ``(width, height)`` of the source image in pixels.
    """

    image_path: Path
    split: str
    annotations: list[CoinAnnotation]
    image_size: tuple[int, int]


@dataclass(frozen=True)
class DatasetInfo:
    """Normalized description of a dataset, loaded from ``description.json``.

    A dataset directory may carry a ``description.json`` (the two downloaded
    datasets do; the custom dataset was given one too). It describes the on-disk
    label format so the reader can normalize it. If it is missing, the reader
    infers a :class:`DatasetInfo` heuristically.

    Attributes
    ----------
    name:
        Short dataset name (e.g. ``"euro-coins-dataset"``).
    format:
        One of ``"raw-yolo"`` (``class cx cy w h``, normalized), ``"roboflow-obb"``
        (four pixel corner points + denomination) or ``"crop"`` (single-coin
        crops, one line per label file).
    image_dir:
        Subdirectory holding the source images (default ``"images"``; the custom
        dataset uses ``"raw-images"``).
    label_dir:
        Subdirectory holding the label files (default ``"labels"``; Roboflow OBB
        uses ``"labelTxt"``).
    label_file_extension:
        Extension of the label files (default ``".txt"``).
    splits:
        For folder-based datasets (Roboflow OBB), the split directory names in
        order. Empty for raw datasets.
    num_classes:
        Number of coin denominations (always 8).
    class_mapping:
        Original label value (string) -> human-readable name.
    canonical_order:
        Canonical denomination order.
    canonical_index_to_denomination:
        Canonical index -> denomination string.
    """

    name: str = ""
    format: str = "raw-yolo"
    image_dir: str = "images"
    label_dir: str = "labels"
    label_file_extension: str = ".txt"
    splits: tuple[str, ...] = ()
    num_classes: int = 8
    class_mapping: dict[str, str] = field(default_factory=dict)
    canonical_order: list[str] = field(default_factory=list)
    canonical_index_to_denomination: dict[str, str] = field(default_factory=dict)
    label_line_format: str = ""
    note: str = ""


#: Normalize the free-form ``format`` strings used in existing ``description.json``
#: files to the canonical values understood by the reader.
_FORMAT_ALIASES = {
    "raw yolo (multi-coin)": "raw-yolo",
    "raw-yolo": "raw-yolo",
    "raw yolo": "raw-yolo",
    "yolo": "raw-yolo",
    "roboflow yolov5-obb": "roboflow-obb",
    "roboflow-obb": "roboflow-obb",
    "roboflow obb": "roboflow-obb",
    "obb": "roboflow-obb",
    "single-coin": "crop",
    "crop": "crop",
}


def normalize_format(fmt: str) -> str:
    """Map a free-form ``format`` string to a canonical value."""
    return _FORMAT_ALIASES.get(fmt.strip().lower(), fmt.strip().lower())


def _json_path(root: Path) -> Path:
    return Path(root) / "description.json"


def load_dataset_info(root: Path) -> DatasetInfo:
    """Load :class:`DatasetInfo` for ``root``.

    Reads ``root/description.json`` if it exists; otherwise infers a reasonable
    :class:`DatasetInfo` from the directory layout.
    """
    import json

    root = Path(root)
    json_path = _json_path(root)
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001
            raise ValueError(f"could not read {json_path}: {exc}") from exc
        return _from_dict(data)
    return _infer_info(root)


def _from_dict(data: dict) -> DatasetInfo:
    fmt = normalize_format(str(data.get("format", "raw-yolo")))
    splits = tuple(data.get("splits", ())) if data.get("splits") else ()
    return DatasetInfo(
        name=str(data.get("name", "")),
        format=fmt,
        image_dir=str(data.get("image_dir", "images")),
        label_dir=str(data.get("label_dir", "labels")),
        label_file_extension=str(data.get("label_file_extension", ".txt")),
        splits=splits,
        num_classes=int(data.get("num_classes", 8)),
        class_mapping={str(k): str(v) for k, v in data.get("class_mapping", {}).items()},
        canonical_order=list(data.get("canonical_order", [])),
        canonical_index_to_denomination={
            str(k): str(v) for k, v in data.get("canonical_index_to_denomination", {}).items()
        },
        label_line_format=str(data.get("label_line_format", "")),
        note=str(data.get("note", "")),
    )


def _infer_info(root: Path) -> DatasetInfo:
    """Infer a :class:`DatasetInfo` from the directory layout of ``root``."""
    root = Path(root)

    # Roboflow OBB: split folders each containing an ``images`` + ``labelTxt``.
    split_dirs = [s for s in ("train", "valid", "test") if (root / s).is_dir()]
    if split_dirs:
        probe = root / split_dirs[0]
        if (probe / "labelTxt").is_dir() and (probe / "images").is_dir():
            return DatasetInfo(
                name=root.name,
                format="roboflow-obb",
                image_dir="images",
                label_dir="labelTxt",
                splits=tuple(split_dirs),
            )

    # Raw YOLO: ``images`` (or ``raw-images``) + ``labels``.
    for image_dir in ("images", "raw-images"):
        if (root / image_dir).is_dir() and (root / "labels").is_dir():
            info = DatasetInfo(name=root.name, format="raw-yolo", image_dir=image_dir, label_dir="labels")
            return _looks_like_crops(root, image_dir, info)

    return DatasetInfo(name=root.name, format="raw-yolo", image_dir="images", label_dir="labels")


def _looks_like_crops(root: Path, image_dir: str, info: DatasetInfo) -> DatasetInfo:
    """If every label file has one line, this is a single-coin crop directory."""
    labels_dir = root / "labels"
    if not labels_dir.is_dir():
        return info
    for lf in labels_dir.glob("*.txt"):
        lines = [ln for ln in lf.read_text().splitlines() if ln.strip()]
        if len(lines) > 1:
            return info
    # All single-line: treat as pre-cropped single-coin.
    return DatasetInfo(
        name=info.name,
        format="crop",
        image_dir=image_dir,
        label_dir=info.label_dir,
        num_classes=info.num_classes,
    )
