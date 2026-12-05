"""Coin label data model, YOLO IO, and dataset export.

The canonical denomination is expressed in **cents** (``1``..``200``). The
canonical class index (``0``..``7``) matches ``coin_cntr``'s ``CLASS_NAMES``:

    ``["1", "2", "5", "10", "20", "50", "100", "200"]``

so ``0=1c``, ``1=2c``, ``2=5c``, ``3=10c``, ``4=20c``, ``5=50c``, ``6=100c``
(1 EUR), ``7=200c`` (2 EUR).

The coarse *groups* used by the color pre-classifier are:

    copper (1/2/5c), gold (10/20/50c), bimetallic (100/200c).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

from PIL import Image, ImageOps

#: Coarse groups used by the color pre-classifier.
Group = Literal["copper", "gold", "bimetallic"]

#: Canonical denomination (cents) -> group.
GROUP_OF_DENOM: dict[int, Group] = {
    1: "copper",
    2: "copper",
    5: "copper",
    10: "gold",
    20: "gold",
    50: "gold",
    100: "bimetallic",
    200: "bimetallic",
}

#: Group -> canonical denominations (cents), for the webapp palette.
DENOMS_IN_GROUP: dict[Group, list[int]] = {
    "copper": [1, 2, 5],
    "gold": [10, 20, 50],
    "bimetallic": [100, 200],
}

#: Canonical class index (0..7) -> denomination in cents.
CLASS_NAMES = ["1", "2", "5", "10", "20", "50", "100", "200"]
DENOM_TO_INDEX: dict[int, int] = {int(name): i for i, name in enumerate(CLASS_NAMES)}
INDEX_TO_DENOM: dict[int, int] = {i: int(name) for i, name in enumerate(CLASS_NAMES)}


@dataclass
class Detection:
    """A detected coin (circle) with optional pre-classification.

    ``cx``/``cy`` are the center in pixels, ``r`` the radius in pixels.
    ``confidence`` is a relative strength from the detector. ``group`` is set by
    the color classifier; ``denom`` (cents) is the human-confirmed denomination.

    ``id`` is the scene coin-instance id (v2): coins that correspond across the
    images of one scene share the same ``id``. ``source`` records where a
    detection came from (``detected`` / ``projected`` / ``unmatched`` /
    ``verify``) so the UI can flag coins that need review.
    """

    cx: float
    cy: float
    r: float
    confidence: float = 1.0
    group: Group | None = None
    denom: int | None = None
    id: int | None = None
    source: str | None = None

    def to_dict(self) -> dict:
        return {
            "cx": self.cx,
            "cy": self.cy,
            "r": self.r,
            "confidence": self.confidence,
            "group": self.group,
            "denom": self.denom,
            "id": self.id,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Detection":
        return cls(
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            r=float(data["r"]),
            confidence=float(data.get("confidence", 1.0)),
            group=data.get("group"),
            denom=None if data.get("denom") is None else int(data["denom"]),
            id=None if data.get("id") is None else int(data["id"]),
            source=data.get("source"),
        )


@dataclass
class YoloObject:
    """One YOLO label line: ``class cx cy w h`` (all normalized)."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class GroundTruth:
    """A ground-truth coin box in **pixel** coordinates.

    ``cx``/``cy`` is the box center in pixels, ``w``/``h`` the pixel box
    size, ``denom`` the denomination in cents. Used to evaluate detected
    circles against the pre-labeled datasets.
    """

    cx: float
    cy: float
    w: float
    h: float
    denom: int

    @property
    def group(self) -> Group:
        return GROUP_OF_DENOM[self.denom]


def parse_yolo_line(line: str) -> YoloObject:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 values, got {len(parts)}: {line!r}")
    cls, cx, cy, w, h = parts
    return YoloObject(int(cls), float(cx), float(cy), float(w), float(h))


def read_yolo_labels(path: Path) -> list[YoloObject]:
    """Read a YOLO label file into a list of :class:`YoloObject`."""
    objects: list[YoloObject] = []
    path = Path(path)
    if not path.exists():
        return objects
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        objects.append(parse_yolo_line(line))
    return objects


def write_yolo_labels(path: Path, objects: Iterable[YoloObject]) -> None:
    """Write :class:`YoloObject` list to a YOLO label file (one line each)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(obj.to_line() for obj in objects) + ("\n" if objects else ""))


def read_working_state(path: Path) -> tuple[list[Detection], bool]:
    """Read a working-label JSON file into ``(detections, done)``.

    Working labels preserve the full editing state (including coins the human
    has not yet classified, ``denom=None``) and the exact circle geometry, which
    the plain YOLO ``class cx cy w h`` format cannot represent. Coordinates are
    in **pixels**. ``done`` records whether the image has been marked finished
    (and therefore qualifies for export).
    """
    path = Path(path)
    if not path.exists():
        return [], False
    data = json.loads(path.read_text())
    out: list[Detection] = []
    for obj in data.get("objects", []):
        out.append(
            Detection(
                cx=float(obj["cx"]),
                cy=float(obj["cy"]),
                r=float(obj["r"]),
                confidence=float(obj.get("confidence", 1.0)),
                group=obj.get("group"),
                denom=None if obj.get("denom") is None else int(obj["denom"]),
                id=None if obj.get("id") is None else int(obj["id"]),
                source=obj.get("source"),
            )
        )
    return out, bool(data.get("done", False))


def write_working_state(path: Path, detections: Iterable[Detection], done: bool) -> None:
    """Write :class:`Detection` list plus a ``done`` flag to a working-label JSON file.

    Pixel coordinates are stored verbatim; ``denom`` may be ``None`` for coins
    the human has not classified yet. ``done`` gates export (only finished
    images are exported).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "done": bool(done),
        "objects": [
            {
                "cx": d.cx,
                "cy": d.cy,
                "r": d.r,
                "confidence": d.confidence,
                "group": d.group,
                "denom": d.denom,
                "id": d.id,
                "source": d.source,
            }
            for d in detections
        ],
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def read_working_labels(path: Path) -> list[Detection]:
    """Compatibility wrapper: return only the :class:`Detection` list.

    Equivalent to :func:`read_working_state` but discards the ``done`` flag.
    """
    detections, _ = read_working_state(path)
    return detections


def write_working_state_if_not_done(path: Path, detections: Iterable[Detection]) -> bool:
    """Write working labels only if the image is not already marked ``done``.

    Automated tools (scene analysis, denomination propagation, re-matching) call
    this instead of :func:`write_working_state` so they can never overwrite an
    image a human has confirmed as ``done`` — a done image's labels are treated
    as final and left untouched. The image's existing ``done`` flag is preserved
    for images that are written.

    Returns ``True`` if the state was written, ``False`` if it was skipped
    because the image is already marked ``done``.
    """
    path = Path(path)
    _, existing_done = read_working_state(path)
    if existing_done:
        return False
    write_working_state(path, detections, existing_done)
    return True


def write_working_labels(path: Path, detections: Iterable[Detection], done: bool = False) -> None:
    """Compatibility wrapper: write a :class:`Detection` list.

    Equivalent to :func:`write_working_state` with ``done`` defaulting to False.
    """
    write_working_state(path, detections, done)


def detection_to_yolo(det: Detection, img_w: int, img_h: int) -> YoloObject:
    """Convert a circle detection to a normalized YOLO box.

    The box is the square circumscribing the circle (``w = h = 2r``). If the
    detection has no ``denom`` there is no class; callers must ensure the class
    is set before writing labels.
    """
    if det.denom is None:
        raise ValueError("detection has no denomination; cannot produce a YOLO label")
    cls = DENOM_TO_INDEX[det.denom]
    w = 2 * det.r
    h = 2 * det.r
    cx = det.cx / img_w
    cy = det.cy / img_h
    wn = w / img_w
    hn = h / img_h
    return YoloObject(cls, min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy)), wn, hn)


def _find_image(images_dir: Path, stem: str) -> Path | None:
    for candidate in images_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return candidate
    return None


def iter_raw_yolo(root: Path) -> list[tuple[str, Path, list[GroundTruth]]]:
    """Yield ``(stem, image_path, ground_truth)`` for a raw YOLO dataset.

    ``root`` must contain ``images/`` and ``labels/``. Class indices are the
    canonical ``0..7`` denomination indices; boxes are converted from normalized
    YOLO to pixel coordinates.
    """
    root = Path(root)
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"expected 'images' and 'labels' under {root}")
    entries: list[tuple[str, Path, list[GroundTruth]]] = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem
        image_path = _find_image(images_dir, stem)
        if image_path is None:
            continue
        img_w, img_h = image_size(image_path)
        objects: list[GroundTruth] = []
        for obj in read_yolo_labels(label_path):
            denom = INDEX_TO_DENOM.get(obj.cls)
            if denom is None:
                continue
            objects.append(
                GroundTruth(
                    cx=obj.cx * img_w,
                    cy=obj.cy * img_h,
                    w=obj.w * img_w,
                    h=obj.h * img_h,
                    denom=denom,
                )
            )
        entries.append((stem, image_path, objects))
    return entries


def iter_obb(root: Path, split: str) -> list[tuple[str, Path, list[GroundTruth]]]:
    """Yield ``(stem, image_path, ground_truth)`` for a Roboflow OBB split.

    ``root`` is a dataset dir with ``train|valid|test`` split dirs, each
    containing ``images/`` + ``labelTxt/``. OBB label lines are
    ``x1 y1 x2 y2 x3 y3 x4 y4 <denom> 0`` (pixel corners, ``<denom>`` in cents).
    Each object is converted to its axis-aligned pixel box.
    """
    root = Path(root)
    split_dir = root / split
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labelTxt"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"expected '{split}/images' and '{split}/labelTxt' under {root}")

    entries: list[tuple[str, Path, list[GroundTruth]]] = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem
        image_path = _find_image(images_dir, stem)
        if image_path is None:
            continue
        objects: list[GroundTruth] = []
        for line in label_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            obj = _parse_obb_line(line)
            if obj is not None:
                objects.append(obj)
        entries.append((stem, image_path, objects))
    return entries


def _parse_obb_line(line: str) -> GroundTruth | None:
    """Parse one Roboflow OBB line into a :class:`GroundTruth`.

    The format is ``x1 y1 x2 y2 x3 y3 x4 y4 <denom> 0`` where the 9th field is
    the denomination **in cents** (matching ``coin_cntr``'s OBB reader), and the
    10th is a trailing difficulty flag. The four corners are in pixel
    coordinates; the axis-aligned box is derived via min/max.
    """
    parts = line.split()
    if len(parts) < 9:
        return None
    try:
        xs = [float(parts[i]) for i in range(0, 8, 2)]
        ys = [float(parts[i]) for i in range(1, 8, 2)]
        denom = int(parts[8])
    except ValueError:
        return None
    if denom not in DENOM_TO_INDEX:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return GroundTruth(cx=(x1 + x2) / 2, cy=(y1 + y2) / 2, w=x2 - x1, h=y2 - y1, denom=denom)


def load_ground_truth(root: Path, *, obb: bool = False, split: str = "test") -> list[tuple[str, Path, list[GroundTruth]]]:
    """Load ground-truth boxes for a pre-labeled dataset.

    ``obb=False`` reads a raw YOLO dataset (``images/`` + ``labels/``).
    ``obb=True`` reads a Roboflow OBB split (``train|valid|test``, each with
    ``images/`` + ``labelTxt/``).
    """
    if obb:
        return iter_obb(root, split)
    return iter_raw_yolo(root)


def export_dataset(
    source_images_dir: Path,
    labels_dir: Path,
    out_root: Path,
    *,
    copy_images: bool = False,
    skip_unclassified: bool = True,
    include_undone: bool = False,
) -> dict[str, int]:
    """Assemble a YOLO dataset at ``out_root``.

    Creates ``out_root/images`` and ``out_root/labels``. ``images`` is a symlink
    to ``source_images_dir`` unless ``copy_images`` is set (avoids duplicating
    large raw images). Each **working-label JSON** file in ``labels_dir`` is
    converted to a YOLO ``.txt`` label in ``out_root/labels`` with the same
    stem. Coins with no denomination yet are dropped when ``skip_unclassified``
    is True.

    By default only images whose working state has ``done=true`` are exported
    (``include_undone=False``); pass ``include_undone=True`` to export every
    labeled image regardless of the ``done`` flag.

    Returns a summary dict of written/skipped counts.
    """
    source_images_dir = Path(source_images_dir).resolve()
    labels_dir = Path(labels_dir).resolve()
    out_root = Path(out_root).resolve()
    out_images = out_root / "images"
    out_labels = out_root / "labels"
    out_labels.mkdir(parents=True, exist_ok=True)

    # images dir
    if out_images.exists() or out_images.is_symlink():
        pass
    elif copy_images:
        import shutil

        shutil.copytree(source_images_dir, out_images)
    else:
        out_images.symlink_to(source_images_dir)

    summary = {"written": 0, "skipped": 0, "missing_image": 0, "not_done": 0}
    for label_path in sorted(labels_dir.glob("*.json")):
        stem = label_path.stem
        image_path = _find_image(source_images_dir, stem)
        if image_path is None:
            summary["missing_image"] += 1
            continue
        img_w, img_h = image_size(image_path)
        detections, done = read_working_state(label_path)
        if not include_undone and not done:
            summary["not_done"] += 1
            continue
        objects: list[YoloObject] = []
        for det in detections:
            if det.denom is None:
                continue  # unclassified coin -> cannot write a class
            objects.append(detection_to_yolo(det, img_w, img_h))
        if not objects:
            summary["skipped"] += 1
            continue
        write_yolo_labels(out_labels / f"{stem}.txt", objects)
        summary["written"] += 1
    return summary


def image_size(path: Path) -> tuple[int, int]:
    """Return ``(width, height)`` for an image file, with EXIF orientation
    applied (so the size matches the oriented pixels used for detection)."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).size
