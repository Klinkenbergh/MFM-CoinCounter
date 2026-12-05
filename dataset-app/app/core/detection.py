"""Classical coin (circle) detection using OpenCV HoughCircles.

Parameters are expressed relative to the image's minimum dimension so the same
config works across the 4000x3000 custom images and the 720x960 labeled ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.labels import Detection


@dataclass
class DetectionConfig:
    """Tunable Hough circle detection parameters (scale-aware)."""

    dp: float = 1.2
    param1: float = 100.0
    param2: float = 25.0
    blur_ksize: int = 9
    # Fractions of the image min dimension.
    min_dist_frac: float = 0.08
    min_radius_frac: float = 0.03
    max_radius_frac: float = 0.15
    # Post-filtering.
    max_overlap_iou: float = 0.6
    #: Suppress a circle whose center lies within this fraction of the kept
    #: circle's radius (merges the concentric duplicates HoughCircles emits).
    center_overlap_frac: float = 1.0
    drop_border_frac: float = 0.0  # 0 = keep edge coins
    reject_background: bool = True
    background_sat_max: float = 0.18
    background_val_min: float = 0.55
    #: Reject a circle whose interior is too smooth (low gray std) to be a coin.
    background_std_min: float = 8.0
    #: Keep only circles whose circumference has strong gradient support
    #: (a real coin has a sharp circular edge; spurious/spanning circles do not).
    #: 0 disables the filter.
    edge_support_min: float = 40.0


def crop_circle(rgb: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Return a square RGB crop around the circle, clamped to image bounds."""
    h, w = rgb.shape[:2]
    x1 = int(max(0, cx - r))
    y1 = int(max(0, cy - r))
    x2 = int(min(w, cx + r))
    y2 = int(min(h, cy + r))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=rgb.dtype)
    return rgb[y1:y2, x1:x2]


def _interior_is_background(rgb: np.ndarray, cx: float, cy: float, r: float, cfg: DetectionConfig) -> bool:
    """Heuristic: is the disk interior uniform and bright/desaturated (background)?"""
    if not cfg.reject_background:
        return False
    crop = crop_circle(rgb, cx, cy, r * 0.75)
    if crop.size < 4:
        return True
    # A coin interior (even a dull one) has engraving/texture -> higher gray std
    # than a smooth background surface.
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < cfg.background_std_min:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0
    mean_sat = float(sat.mean())
    mean_val = float(val.mean())
    return mean_sat < cfg.background_sat_max and mean_val > cfg.background_val_min


def _iou_boxes(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two axis-aligned boxes ``(cx, cy, w, h)`` in pixels."""
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_area = a[2] * a[3]
    b_area = b[2] * b[3]
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def detect_coins(rgb: np.ndarray, config: DetectionConfig | None = None) -> list[Detection]:
    """Detect coins in an RGB image (HxWx3 uint8) as circles.

    Returns a list of :class:`Detection` (center/radius in pixels), filtered for
    overlaps and, optionally, background-like interiors.
    """
    config = config or DetectionConfig()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {rgb.shape}")

    h, w = rgb.shape[:2]
    min_dim = min(h, w)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (config.blur_ksize, config.blur_ksize), 0)

    # Gradient magnitude (for the edge-support filter).
    grad: np.ndarray | None = None
    if config.edge_support_min > 0:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

    min_dist = max(1, int(config.min_dist_frac * min_dim))
    min_radius = max(1, int(config.min_radius_frac * min_dim))
    max_radius = max(min_radius + 1, int(config.max_radius_frac * min_dim))

    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=config.dp,
        minDist=min_dist,
        param1=config.param1,
        param2=config.param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    raw: list[Detection] = []
    if circles is not None:
        n = len(circles[0])
        for i, (x, y, r) in enumerate(circles[0]):
            cx, cy, radius = float(x), float(y), float(r)
            if config.drop_border_frac > 0:
                margin = config.drop_border_frac * min_dim
                if cx < margin or cy < margin or cx > w - margin or cy > h - margin:
                    continue
            if _interior_is_background(rgb, cx, cy, radius, config):
                continue
            if grad is not None and _edge_support(grad, cx, cy, radius) < config.edge_support_min:
                continue
            # HoughCircles returns circles sorted by accumulator strength, so
            # earlier = stronger; use a simple rank-based confidence.
            confidence = max(0.0, 1.0 - i / max(1, n))
            raw.append(Detection(cx=cx, cy=cy, r=radius, confidence=confidence))

    return _nms(raw, config.max_overlap_iou, config.center_overlap_frac)


def _edge_support(grad: np.ndarray, cx: float, cy: float, r: float, samples: int = 120) -> float:
    """Mean gradient magnitude sampled along the circle circumference.

    A real coin has a sharp, continuous circular edge, so its circumference
    lies on strong gradient. Spurious/spanning circles cross weak regions and
    score lower. ``grad`` is the Sobel gradient magnitude of the gray image.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    h, w = grad.shape[:2]
    xs = np.clip((cx + r * np.cos(theta)).astype(int), 0, w - 1)
    ys = np.clip((cy + r * np.sin(theta)).astype(int), 0, h - 1)
    return float(grad[ys, xs].mean())


def _nms(detections: list[Detection], max_overlap_iou: float, center_overlap_frac: float = 0.75) -> list[Detection]:
    """Greedy non-max suppression on overlapping circles.

    A candidate is dropped if its box IoU with a kept circle exceeds
    ``max_overlap_iou`` **or** if its center lies within
    ``center_overlap_frac`` of a kept circle's radius (which merges the
    concentric duplicates that HoughCircles often emits around a single coin).
    """
    kept: list[Detection] = []
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    for det in ordered:
        box = (det.cx, det.cy, 2 * det.r, 2 * det.r)
        overlap = False
        for other in kept:
            obox = (other.cx, other.cy, 2 * other.r, 2 * other.r)
            if _iou_boxes(box, obox) > max_overlap_iou:
                overlap = True
                break
            dist = np.hypot(det.cx - other.cx, det.cy - other.cy)
            if dist < center_overlap_frac * max(det.r, other.r):
                overlap = True
                break
        if not overlap:
            kept.append(det)
    # Keep the original (detector) order for stability.
    return sorted(kept, key=lambda d: (d.cy, d.cx))
