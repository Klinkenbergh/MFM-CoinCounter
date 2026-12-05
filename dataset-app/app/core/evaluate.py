"""Evaluate circle detection + color pre-classification against a labeled dataset.

Ground truth boxes are loaded as :class:`GroundTruth` (pixel space). Detections
are matched greedily to ground-truth boxes by IoU (best first by confidence).
Detection metrics (precision / recall / center error) and classification metrics
(3-way group confusion matrix + accuracy) are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.core.color import ColorConfig, classify_group
from app.core.detection import DetectionConfig, _iou_boxes, crop_circle, detect_coins
from app.core.labels import GroundTruth, load_ground_truth

GROUPS = ("copper", "gold", "bimetallic")


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as an RGB array with EXIF orientation applied.

    Browsers apply EXIF orientation when decoding (so a phone photo with
    ``Orientation=6`` displays rotated), so detection must run in the same
    oriented space or the circles land in the wrong place. ``exif_transpose``
    is a no-op for images without a non-trivial orientation tag.
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


@dataclass
class DetectionMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0


@dataclass
class ClassificationMetrics:
    correct: int = 0
    total: int = 0
    #: actual group -> {predicted group: count}
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


@dataclass
class EvalMetrics:
    n_images: int = 0
    detection: DetectionMetrics = field(default_factory=DetectionMetrics)
    classification: ClassificationMetrics = field(default_factory=ClassificationMetrics)
    center_error: float = 0.0  # mean center distance normalized by GT diameter


def _match(
    dets: list, gts: list[GroundTruth], iou_threshold: float
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    matches: list[tuple[int, int]] = []
    matched_dets: set[int] = set()
    matched_gts: set[int] = set()
    for i in sorted(range(len(dets)), key=lambda k: dets[k].confidence, reverse=True):
        best_j = -1
        best_iou = iou_threshold
        for j, gt in enumerate(gts):
            if j in matched_gts:
                continue
            det_box = (dets[i].cx, dets[i].cy, 2 * dets[i].r, 2 * dets[i].r)
            gt_box = (gt.cx, gt.cy, gt.w, gt.h)
            iou = _iou_boxes(det_box, gt_box)
            if iou >= best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matches.append((i, best_j))
            matched_dets.add(i)
            matched_gts.add(best_j)
    return matches, matched_dets, matched_gts


def evaluate_dataset(
    root: Path,
    *,
    obb: bool = False,
    split: str = "test",
    detection_config: DetectionConfig | None = None,
    color_config: ColorConfig | None = None,
    iou_threshold: float = 0.5,
    limit: int | None = None,
) -> EvalMetrics:
    """Evaluate detection + color classification on a labeled dataset."""
    detection_config = detection_config or DetectionConfig()
    color_config = color_config or ColorConfig()

    entries = load_ground_truth(root, obb=obb, split=split)
    if limit is not None:
        entries = entries[:limit]

    metrics = EvalMetrics(n_images=len(entries))
    center_errors: list[float] = []

    for stem, image_path, gts in entries:
        rgb = load_rgb(image_path)
        dets = detect_coins(rgb, detection_config)
        # Set the group on each detection.
        for det in dets:
            det.group = classify_group(crop_circle(rgb, det.cx, det.cy, det.r), color_config)

        matches, matched_dets, matched_gts = _match(dets, gts, iou_threshold)

        metrics.detection.tp += len(matches)
        metrics.detection.fp += len(dets) - len(matches)
        metrics.detection.fn += len(gts) - len(matches)

        for i, j in matches:
            det = dets[i]
            gt = gts[j]
            assert det.group is not None
            actual = gt.group
            predicted = det.group
            metrics.classification.total += 1
            if actual == predicted:
                metrics.classification.correct += 1
            metrics.classification.confusion.setdefault(actual, {}).setdefault(predicted, 0)
            metrics.classification.confusion[actual][predicted] += 1

            diameter = max(gt.w, gt.h, 1.0)
            err = np.hypot(det.cx - gt.cx, det.cy - gt.cy) / diameter
            center_errors.append(float(err))

    metrics.center_error = float(np.mean(center_errors)) if center_errors else 0.0
    return metrics


def format_metrics(metrics: EvalMetrics) -> str:
    d = metrics.detection
    c = metrics.classification
    lines: list[str] = []
    lines.append(f"Images evaluated: {metrics.n_images}")
    lines.append(
        f"Detection  TP={d.tp} FP={d.fp} FN={d.fn}  precision={d.precision:.3f} recall={d.recall:.3f}"
    )
    lines.append(f"Mean center error (frac of GT diameter): {metrics.center_error:.4f}")
    lines.append(
        f"Group classification  accuracy={c.accuracy:.3f}  ({c.correct}/{c.total})"
    )
    lines.append("Confusion matrix (rows=actual, cols=predicted):")
    header = "            " + "".join(f"{g:>12}" for g in GROUPS)
    lines.append(header)
    for actual in GROUPS:
        row = c.confusion.get(actual, {})
        cells = "".join(f"{row.get(pred, 0):>12}" for pred in GROUPS)
        lines.append(f"{actual:>12}  {cells}")
    return "\n".join(lines)
