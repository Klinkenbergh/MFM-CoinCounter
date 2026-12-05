"""Visualization helpers for debugging detections."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.labels import Detection

#: Color per coarse group (BGR, for OpenCV drawing).
GROUP_COLORS = {
    "copper": (0, 0, 255),  # red
    "gold": (0, 200, 255),  # yellow
    "bimetallic": (255, 0, 0),  # blue
    None: (128, 128, 128),  # gray
}


def draw_detections(rgb: np.ndarray, detections: list[Detection], show_group: bool = True) -> np.ndarray:
    """Return a copy of ``rgb`` (RGB) with detected circles drawn on it."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        color = GROUP_COLORS.get(det.group if show_group else None, (128, 128, 128))
        cv2.circle(bgr, (int(det.cx), int(det.cy)), int(det.r), color, 3)
        cv2.circle(bgr, (int(det.cx), int(det.cy)), 2, (0, 255, 0), -1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_annotated(rgb: np.ndarray, detections: list[Detection], path: Path) -> None:
    """Save an annotated image (RGB) to ``path``."""
    annotated = draw_detections(rgb, detections)
    cv2.imwrite(str(path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
