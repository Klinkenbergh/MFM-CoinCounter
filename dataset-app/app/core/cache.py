"""On-disk cache for detection/color results and scene analysis.

Caching makes re-opening an image instant (the expensive HoughCircles +
color-classification pass only runs once per config/image version) and lets
scene analysis be re-run cheaply.

Cache layout under ``data/cache/``:

* ``detections/<stem>.json`` — per-image detection/color result, keyed by a
  stable hash of the active detection+color config **and** the source image
  mtime. Any change to the config or to the image invalidates the entry.
* ``scenes/<scene_id>.json`` — per-scene correspondence result, keyed by the
  scene stem list, the config hash, and each image's mtime.

The cache is deliberately dumb: the caller is responsible for computing/updating
it. Nothing here mutates labels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.core.color import ColorConfig
from app.core.detection import DetectionConfig
from app.core.labels import Detection


def config_hash(detection: DetectionConfig, color: ColorConfig) -> str:
    """Return a stable, short hash of the active detection+color configs."""
    payload = {
        "detection": detection.__dict__,
        "color": color.__dict__,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _image_mtime(path: Path) -> float:
    return path.stat().st_mtime


class DetectionCache:
    """Per-image detection/color result cache on disk."""

    def __init__(self, root: Path):
        self.root = Path(root) / "detections"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, stem: str) -> Path:
        return self.root / f"{stem}.json"

    def get(
        self,
        stem: str,
        image_path: Path,
        detection: DetectionConfig,
        color: ColorConfig,
    ) -> dict | None:
        """Return the cached ``{width, height, objects}`` payload or ``None``.

        ``None`` means the cache is empty or stale (config or image changed).
        """
        p = self._path(stem)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        if data.get("config_hash") != config_hash(detection, color):
            return None
        if data.get("image_mtime") != _image_mtime(image_path):
            return None
        return {"width": data["width"], "height": data["height"], "objects": data["objects"]}

    def put(
        self,
        stem: str,
        image_path: Path,
        detection: DetectionConfig,
        color: ColorConfig,
        width: int,
        height: int,
        objects: list[Detection],
    ) -> None:
        """Write a detection/color result to the cache."""
        payload = {
            "stem": stem,
            "config_hash": config_hash(detection, color),
            "image_mtime": _image_mtime(image_path),
            "width": width,
            "height": height,
            "objects": [d.to_dict() for d in objects],
        }
        self._path(stem).write_text(json.dumps(payload, indent=2) + "\n")


class SceneCache:
    """Per-scene correspondence result cache on disk."""

    def __init__(self, root: Path):
        self.root = Path(root) / "scenes"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, scene_id: str) -> Path:
        return self.root / f"{scene_id}.json"

    def get(self, scene_id: str) -> dict | None:
        p = self._path(scene_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, scene_id: str, payload: dict) -> None:
        self._path(scene_id).write_text(json.dumps(payload, indent=2) + "\n")
