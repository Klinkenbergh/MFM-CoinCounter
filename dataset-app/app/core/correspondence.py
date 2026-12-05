"""Multi-image scene correspondence for the custom coin photos.

The consecutive photos of one layout are multiple views of an approximately
planar scene (coins on a table), so a single homography maps the table between
any two views. We use that to:

* group the photos into **scenes** (by timestamp gap),
* match coins across views (project reference centers, then verify by
  appearance),
* improve detection (add missed coins projected from the reference; flag
  spurious detections that correspond to nothing),
* propagate denominations from a single **reference** image to every matched
  coin in the scene.

The functions here are dependency-light (OpenCV + numpy + the existing
detection/color code) so they can be driven from the CLI, the webapp, or tests.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.core.color import ColorConfig, classify_group
from app.core.detection import DetectionConfig, crop_circle, detect_coins
from app.core.evaluate import load_rgb
from app.core.labels import GROUP_OF_DENOM, Detection

#: Gap (seconds) between consecutive photos above which a new scene starts.
SCENE_GAP_SECONDS = 15.0

#: Downscale target (longest edge) for feature extraction. Features are computed
#: on a small copy for speed; detection stays at full resolution.
FEATURE_MAX_DIM = 1200

#: Feature matcher params (SIFT + BFMatcher with the Lowe ratio test).
LOWE_RATIO = 0.75
MIN_GOOD_MATCHES = 8

#: Homography RANSAC reprojection threshold (pixels, in feature-image space).
RANSAC_THRESH = 3.0

#: A detected circle within this fraction of the projected coin radius is a
#: candidate match for a projected reference center.
MATCH_TOLERANCE_FRAC = 0.45

#: Normalized cross-correlation in [-1, 1] at/above which a candidate match is
#: accepted by appearance.
APPEARANCE_MIN = 0.40

#: Square side of the appearance crop descriptor.
DESCRIPTOR_SIZE = 64

#: A rough annotation snaps to the nearest detection within this fraction of its
#: radius; otherwise the rough circle is kept as-is (coins the detector missed).
REFINE_SNAP_TOL = 0.6

#: A reference coin matched in fewer than this many views is "appears in only a
#: single image" and flagged as low-support (candidate spurious detection).
MIN_CONSISTENT_VIEWS = 2

#: A projected coin's radius is floored at this fraction of the reference coin's
#: radius (scaled by the relative image size) so a degenerate / low-inlier
#: homography can't collapse a coin to a pixel-size dot.
MIN_PROJECTED_RADIUS_FRAC = 0.3


# --------------------------------------------------------------------------- #
# Scene grouping
# --------------------------------------------------------------------------- #


def parse_stem_timestamp(stem: str) -> float | None:
    """Parse a ``YYYYMMDD_HHMMSS`` stem into an epoch timestamp (or ``None``)."""
    for fmt in ("%Y%m%d_%H%M%S", "%Y%m%d_%H%M%S.%f"):
        try:
            return datetime.strptime(stem, fmt).timestamp()
        except ValueError:
            continue
    return None


def suggest_scenes(stems: list[str], gap_seconds: float = SCENE_GAP_SECONDS) -> list[list[str]]:
    """Group ``stems`` into scenes by timestamp gap.

    Images are sorted by their parsed timestamp; a new scene starts whenever the
    gap to the previous image exceeds ``gap_seconds``. Images that carry no
    parseable timestamp are kept in their given (sorted) order and start a new
    scene.
    """
    indexed: list[tuple[str, float]] = []
    for s in stems:
        ts = parse_stem_timestamp(s)
        if ts is None:
            ts = float("inf")
        indexed.append((s, ts))
    indexed.sort(key=lambda t: (t[1], t[0]))

    scenes: list[list[str]] = []
    current: list[str] = []
    prev_ts: float | None = None
    for stem, ts in indexed:
        if current and prev_ts is not None and (ts - prev_ts) > gap_seconds:
            scenes.append(current)
            current = []
        current.append(stem)
        prev_ts = ts
    if current:
        scenes.append(current)
    return scenes


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #


def _find_image(image_dir: Path, stem: str) -> Path | None:
    for candidate in image_dir.glob(f"{stem}.*"):
        if candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return candidate
    return None


def _detect_stem(
    stem: str,
    image_dir: Path,
    detection: DetectionConfig,
    color: ColorConfig,
) -> tuple[Path, np.ndarray, list[Detection]]:
    """Detect + colour-classify one stem; returns ``(path, rgb, detections)``."""
    path = _find_image(image_dir, stem)
    if path is None:
        raise FileNotFoundError(f"no image with stem '{stem}' in {image_dir}")
    rgb = load_rgb(path)
    dets = detect_coins(rgb, detection)
    for d in dets:
        d.group = classify_group(crop_circle(rgb, d.cx, d.cy, d.r), color)
    return path, rgb, dets


def _refine_with_rough(
    rgb: np.ndarray,
    rough: list[dict],
    dets: list[Detection],
    color: ColorConfig,
) -> list[Detection]:
    """Refine rough user annotations into accurate circles.

    ``rough`` is ``[{cx, cy, r}, ...]`` (the user's approximate coin positions).
    Each rough circle snaps to the nearest detected circle within
    ``REFINE_SNAP_TOL`` of its radius (adopting the detection's accurate
    geometry); if there is no nearby detection the rough circle is kept as-is
    (so the user can add coins the detector missed). The rough set **replaces**
    the detection set for that image — detections not near any rough circle are
    dropped. Circles without a detection are colour-classified on the fly.
    """
    if not rough:
        # No rough annotations for this image: keep the detector's circles.
        return dets
    refined: list[Detection] = []
    used: set[int] = set()
    for rc in rough:
        rcx, rcy = float(rc["cx"]), float(rc["cy"])
        rr = float(rc.get("r", 20.0))
        # Rough circles need a usable radius for snapping / cropping.
        rr = max(rr, 8.0)
        tol = REFINE_SNAP_TOL * max(rr, 1.0)
        best: int | None = None
        best_dist = float("inf")
        for di, det in enumerate(dets):
            if di in used:
                continue
            dist = float(np.hypot(det.cx - rcx, det.cy - rcy))
            if dist <= tol and dist < best_dist:
                best, best_dist = di, dist
        if best is not None:
            used.add(best)
            refined.append(dets[best])
        else:
            d = Detection(cx=rcx, cy=rcy, r=rr, confidence=1.0, source="rough")
            d.group = classify_group(crop_circle(rgb, rcx, rcy, rr), color)
            refined.append(d)
    return refined


def _gray_small(rgb: np.ndarray, max_dim: int = FEATURE_MAX_DIM) -> tuple[np.ndarray, float]:
    """Return a grayscale copy downscaled to ``max_dim`` and its scale factor."""
    h, w = rgb.shape[:2]
    scale = max_dim / max(h, w)
    if scale >= 1.0:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 1.0
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), scale


def _homography(
    ref_gray: np.ndarray, tgt_gray: np.ndarray
) -> tuple[np.ndarray | None, int]:
    """Fit a homography mapping ``ref_gray`` -> ``tgt_gray`` via SIFT + RANSAC.

    Returns ``(H, inliers)`` where ``H`` is ``None`` if a stable homography
    could not be fitted.
    """
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(ref_gray, None)
    kp2, des2 = sift.detectAndCompute(tgt_gray, None)
    if des1 is None or des2 is None or len(kp1) < MIN_GOOD_MATCHES or len(kp2) < MIN_GOOD_MATCHES:
        return None, 0
    matcher = cv2.BFMatcher()
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in knn if m.distance < LOWE_RATIO * n.distance]
    if len(good) < MIN_GOOD_MATCHES:
        return None, len(good)
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESH)
    inliers = int(mask.sum()) if mask is not None else 0
    if H is None or inliers < MIN_GOOD_MATCHES:
        return None, inliers
    return H, inliers


def _project(H: np.ndarray, x: float, y: float, ref_scale: float, tgt_scale: float) -> tuple[float, float]:
    """Project a full-res reference point into full-res target space via ``H``."""
    p = H @ np.array([x * ref_scale, y * ref_scale, 1.0])
    px, py = p[0] / p[2], p[1] / p[2]
    return float(px / tgt_scale), float(py / tgt_scale)


def _projected_radius(H: np.ndarray, cx: float, cy: float, r: float, ref_scale: float, tgt_scale: float) -> float:
    p1 = _project(H, cx, cy, ref_scale, tgt_scale)
    p2 = _project(H, cx + r, cy, ref_scale, tgt_scale)
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def _projected_radius_safe(
    H: np.ndarray, cx: float, cy: float, r: float, ref_scale: float, tgt_scale: float
) -> float:
    """Projected radius, floored so a degenerate homography can't yield a
    pixel-size coin.

    A real coin is roughly the same apparent size across the photos, so the
    projected radius should be a reasonable fraction of the reference radius
    (scaled by the relative image size). If ``H`` is poor the raw projection can
    collapse to a fraction of a pixel; clamp it so the coin stays visible and
    usable.
    """
    pr = _projected_radius(H, cx, cy, r, ref_scale, tgt_scale)
    floor = MIN_PROJECTED_RADIUS_FRAC * r * (tgt_scale / ref_scale)
    return max(pr, floor)


def _projected_ellipse(
    H: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    ref_scale: float,
    tgt_scale: float,
    n: int = 36,
) -> dict:
    """Project a reference circle into the target frame and fit an ellipse.

    A circle on the table maps to an **ellipse** under the perspective
    homography (the projective distortion the user wants captured). We sample
    points on the reference circle, project them through ``H``, and fit an
    ellipse with ``cv2.fitEllipse``. Returns ``{"cx", "cy", "a", "b", "angle"}``
    in full-resolution target pixels (``angle`` in degrees).
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xs = cx + r * np.cos(angles)
    ys = cy + r * np.sin(angles)
    pts = np.array([_project(H, float(x), float(y), ref_scale, tgt_scale) for x, y in zip(xs, ys)], dtype=np.float32)
    if len(pts) < 5:
        return {"cx": cx, "cy": cy, "a": r, "b": r, "angle": 0.0}
    (ecx, ecy), (ma, ma2), angle = cv2.fitEllipse(pts)
    return {
        "cx": float(ecx),
        "cy": float(ecy),
        "a": float(ma),
        "b": float(ma2),
        "angle": float(angle),
    }


def _crop_descriptor(rgb: np.ndarray, cx: float, cy: float, r: float, size: int = DESCRIPTOR_SIZE) -> tuple[np.ndarray, np.ndarray] | None:
    crop = crop_circle(rgb, cx, cy, r)
    if crop.size == 0 or min(crop.shape[:2]) < 2:
        return None
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    mask = (xx - center) ** 2 + (yy - center) ** 2 <= (size * 0.42) ** 2
    return resized, mask


def _appearance_similarity(
    a: tuple[np.ndarray, np.ndarray] | None,
    b: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    """Normalized cross-correlation over the masked coin interior ([-1, 1])."""
    if a is None or b is None:
        return 0.0
    av = a[0][a[1]].ravel().astype(np.float32)
    bv = b[0][b[1]].ravel().astype(np.float32)
    if av.size < 16 or bv.size < 16:
        return 0.0
    a0 = av - av.mean()
    b0 = bv - bv.mean()
    denom = float(np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum()))
    if denom < 1e-6:
        return 0.0
    return float((a0 * b0).sum() / denom)


# --------------------------------------------------------------------------- #
# Scene analysis
# --------------------------------------------------------------------------- #


@dataclass
class CoinView:
    """A coin's position/appearance in one view of a scene."""

    cx: float
    cy: float
    r: float
    source: str  # reference / matched / projected / unmatched / detected
    similarity: float | None = None
    confidence: float = 1.0
    #: Projected ellipse (cx, cy, a, b, angle) of the reference circle under the
    #: view homography; captures the perspective distortion for accurate cutting.
    ellipse: dict | None = None


@dataclass
class SceneResult:
    """The outcome of analysing one scene."""

    scene_id: str
    stems: list[str]
    reference: str
    config_hash: str
    #: id -> reference coin geometry (used for propagation / display).
    reference_coins: list[dict]
    #: stem -> list of CoinView (id = position in reference_coins, or None).
    views: dict[str, list[CoinView]]
    stats: dict
    low_inlier: list[str] = field(default_factory=list)
    #: stem -> {"H": [9 floats], "ref_scale", "tgt_scale"} for the reference->stem
    #: homography, so the projective transform can be recovered for later cutting.
    homographies: dict[str, dict] = field(default_factory=dict)
    #: reference coin index -> number of views (incl. reference) it was matched in.
    coin_support: dict[int, int] = field(default_factory=dict)
    #: reference coin indices with low cross-view support (appear in few views).
    low_support: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "scene_id": self.scene_id,
            "stems": self.stems,
            "reference": self.reference,
            "config_hash": self.config_hash,
            "reference_coins": self.reference_coins,
            "images": {
                stem: [
                    {
                        "cx": v.cx,
                        "cy": v.cy,
                        "r": v.r,
                        "confidence": v.confidence,
                        "source": v.source,
                        "similarity": v.similarity,
                        "ellipse": v.ellipse,
                    }
                    for v in views
                ]
                for stem, views in self.views.items()
            },
            "stats": self.stats,
            "low_inlier": self.low_inlier,
            "homographies": self.homographies,
            "coin_support": self.coin_support,
            "low_support": self.low_support,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SceneResult":
        views: dict[str, list[CoinView]] = {}
        for stem, objs in data.get("images", {}).items():
            views[stem] = [
                CoinView(
                    cx=o["cx"],
                    cy=o["cy"],
                    r=o["r"],
                    source=o["source"],
                    similarity=o.get("similarity"),
                    confidence=o.get("confidence", 1.0),
                    ellipse=o.get("ellipse"),
                )
                for o in objs
            ]
        return cls(
            scene_id=data["scene_id"],
            stems=data["stems"],
            reference=data["reference"],
            config_hash=data["config_hash"],
            reference_coins=data["reference_coins"],
            views=views,
            stats=data["stats"],
            low_inlier=data.get("low_inlier", []),
            homographies=data.get("homographies", {}),
            coin_support={int(k): v for k, v in data.get("coin_support", {}).items()},
            low_support=list(data.get("low_support", [])),
        )


def _match_view(
    reference_coins: list[dict],
    target_dets: list[Detection],
    target_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    H: np.ndarray,
    ref_scale: float,
    tgt_scale: float,
) -> tuple[list[CoinView], int, int]:
    """Match reference coins into one target view.

    Returns ``(views, matched_count, projected_count)``. ``views`` covers every
    reference coin plus the unmatched target detections.
    """
    # Project each reference coin center and find the nearest target detection.
    matches: list[tuple[int, int, float]] = []  # (ref_idx, det_idx, similarity)
    used_dets: set[int] = set()
    for idx, rc in enumerate(reference_coins):
        px, py = _project(H, rc["cx"], rc["cy"], ref_scale, tgt_scale)
        pr = _projected_radius_safe(H, rc["cx"], rc["cy"], rc["r"], ref_scale, tgt_scale)
        tol = MATCH_TOLERANCE_FRAC * pr
        best: int | None = None
        best_dist = float("inf")
        for di, det in enumerate(target_dets):
            if di in used_dets:
                continue
            dist = float(np.hypot(det.cx - px, det.cy - py))
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best = di
        if best is not None:
            used_dets.add(best)
            matches.append((idx, best, best_dist))

    # Appearance verification for each candidate match.
    verified: list[tuple[int, int, float]] = []
    rejected_dets: set[int] = set()
    for idx, di, dist in matches:
        rc = reference_coins[idx]
        td = target_dets[di]
        sim = _appearance_similarity(
            _crop_descriptor(ref_rgb, rc["cx"], rc["cy"], rc["r"]),
            _crop_descriptor(target_rgb, td.cx, td.cy, td.r),
        )
        if sim >= APPEARANCE_MIN:
            verified.append((idx, di, sim))
        else:
            rejected_dets.add(di)

    # Build per-coin views. Reference coins that were not matched to a verified
    # detection become "projected" (add a synthetic coin at the projected spot).
    views: list[CoinView] = []
    matched_by_ref: dict[int, tuple[int, float]] = {}
    for idx, di, sim in verified:
        matched_by_ref[idx] = (di, sim)

    for idx, rc in enumerate(reference_coins):
        # The projected ellipse is the reference circle warped by H — it is the
        # true perspective shape of the coin in this view.
        ellipse = _projected_ellipse(H, rc["cx"], rc["cy"], rc["r"], ref_scale, tgt_scale)
        if idx in matched_by_ref:
            di, sim = matched_by_ref[idx]
            td = target_dets[di]
            views.append(CoinView(td.cx, td.cy, td.r, "matched", sim, td.confidence, ellipse))
        else:
            px, py = _project(H, rc["cx"], rc["cy"], ref_scale, tgt_scale)
            pr = _projected_radius_safe(H, rc["cx"], rc["cy"], rc["r"], ref_scale, tgt_scale)
            views.append(CoinView(px, py, pr, "projected", None, 1.0, ellipse))

    # Target detections with no verified match are candidate false positives.
    matched_dets = {di for _, di, _ in verified}
    for di, det in enumerate(target_dets):
        if di in matched_dets or di in rejected_dets:
            continue
        views.append(CoinView(det.cx, det.cy, det.r, "unmatched", None, det.confidence))

    return views, len(verified), sum(1 for v in views if v.source == "projected")


def analyze_scene(
    scene_id: str,
    stems: list[str],
    reference: str,
    image_dir: Path,
    detection: DetectionConfig,
    color: ColorConfig,
    config_hash: str,
    reference_labels: dict[str, dict] | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    rough_labels: dict[str, list[dict]] | None = None,
) -> SceneResult:
    """Detect + correspond all images in a scene and improve detection.

    ``reference_labels`` maps a reference coin index to a working-label dict
    (used to seed reference denominations when the reference was already
    labeled). ``on_progress`` (if given) is called as
    ``on_progress(done, total, stem)`` after each image is processed, so a
    caller can report live progress. ``rough_labels`` maps a stem to a list of
    ``{cx, cy, r}`` rough circles; for covered stems the rough set **replaces**
    the detection set (each circle is refined to the nearest detection, see
    :func:`_refine_with_rough`). Returns a :class:`SceneResult`.
    """
    if reference not in stems:
        raise ValueError(f"reference '{reference}' not in scene stems {stems}")

    total = len(stems)

    # Detect the reference first so it is available for matching every other view.
    ref_path, ref_rgb, ref_dets = _detect_stem(reference, image_dir, detection, color)

    # Build the reference coin list. If the user supplied rough annotations for
    # the reference, refine the detection set first (but labeled reference coins
    # from reference_labels still take precedence).
    ref_dets = _refine_with_rough(ref_rgb, rough_labels[reference], ref_dets, color) if rough_labels and reference in rough_labels else ref_dets
    reference_coins: list[dict] = []
    if reference_labels:
        for idx, rc in enumerate(reference_labels):
            reference_coins.append(
                {
                    "cx": rc["cx"],
                    "cy": rc["cy"],
                    "r": rc["r"],
                    "denom": rc.get("denom"),
                    "group": rc.get("group"),
                }
            )
    else:
        for det in ref_dets:
            reference_coins.append(
                {"cx": det.cx, "cy": det.cy, "r": det.r, "denom": det.denom, "group": det.group}
            )

    views: dict[str, list[CoinView]] = {
        reference: [
            CoinView(rc["cx"], rc["cy"], rc["r"], "reference", None, 1.0, {"cx": rc["cx"], "cy": rc["cy"], "a": rc["r"], "b": rc["r"], "angle": 0.0})
            for rc in reference_coins
        ]
    }

    stats = {"matched": 0, "added": 0, "unmatched": 0}
    low_inlier: list[str] = []
    homographies: dict[str, dict] = {
        reference: {"H": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "ref_scale": 1.0, "tgt_scale": 1.0}
    }
    coin_support = {i: 1 for i in range(len(reference_coins))}

    ref_gray, ref_scale = _gray_small(ref_rgb)

    if on_progress:
        on_progress(1, total, reference)

    done = 1
    for stem in stems:
        if stem == reference:
            continue
        path, rgb, dets = _detect_stem(stem, image_dir, detection, color)
        if rough_labels and stem in rough_labels:
            dets = _refine_with_rough(rgb, rough_labels[stem], dets, color)
        tgt_gray, tgt_scale = _gray_small(rgb)
        H, inliers = _homography(ref_gray, tgt_gray)
        if H is None:
            # Could not fit a stable homography; keep plain detections.
            views[stem] = [CoinView(d.cx, d.cy, d.r, "detected", None, d.confidence) for d in dets]
            low_inlier.append(stem)
            stats["unmatched"] += len(dets)
        else:
            homographies[stem] = {
                "H": H.flatten().tolist(),
                "ref_scale": ref_scale,
                "tgt_scale": tgt_scale,
            }
            v, matched, added = _match_view(reference_coins, dets, rgb, ref_rgb, H, ref_scale, tgt_scale)
            views[stem] = v
            stats["matched"] += matched
            stats["added"] += added
            stats["unmatched"] += sum(1 for x in v if x.source == "unmatched")
            if inliers < 2 * MIN_GOOD_MATCHES:
                low_inlier.append(stem)
            # Cross-view support: count how many views each reference coin was
            # matched in (the reference itself counts as one view).
            for idx in range(min(len(v), len(reference_coins))):
                if v[idx].source == "matched":
                    coin_support[idx] += 1
        done += 1
        if on_progress:
            on_progress(done, total, stem)

    low_support = [i for i, sup in coin_support.items() if sup < MIN_CONSISTENT_VIEWS]

    return SceneResult(
        scene_id=scene_id,
        stems=stems,
        reference=reference,
        config_hash=config_hash,
        reference_coins=reference_coins,
        views=views,
        stats=stats,
        low_inlier=low_inlier,
        homographies=homographies,
        coin_support=coin_support,
        low_support=low_support,
    )


# --------------------------------------------------------------------------- #
# Propagation
# --------------------------------------------------------------------------- #


def propagate(
    scene: SceneResult,
    reference_denoms: dict[int, int],
) -> dict[str, list[dict]]:
    """Propagate denominations from the reference to every matched coin.

    ``reference_denoms`` maps a reference coin index (``id``) to a denomination
    in cents. Returns ``{stem: [object_dict...]}`` where matched/projected coins
    inherit the denomination (and group) of their reference coin, and the
    reference image's own coins are updated too.
    """
    out: dict[str, list[dict]] = {}
    ref_denom_by_idx = reference_denoms
    n_ref = len(scene.reference_coins)
    for stem, coins in scene.views.items():
        objs: list[dict] = []
        for idx, v in enumerate(coins):
            # Matched/projected coins (and every reference coin) carry the
            # reference coin index as their id; unmatched/detected coins do not.
            carries_id = stem == scene.reference or v.source in ("matched", "projected")
            obj = {
                "cx": v.cx,
                "cy": v.cy,
                "r": v.r,
                "confidence": v.confidence,
                "group": None,
                "denom": None,
                "id": idx if carries_id else None,
                "source": v.source,
            }
            # Inherit the reference denomination. For the reference stem and every
            # matched/projected coin, the *current* reference denominations (passed
            # in from the saved reference labels) are the source of truth; fall back
            # to the reference-coins snapshot for coins not yet labeled.
            if carries_id and idx in ref_denom_by_idx:
                denom = ref_denom_by_idx[idx]
                obj["denom"] = denom
                obj["group"] = GROUP_OF_DENOM[denom]
            elif stem == scene.reference:
                rc = scene.reference_coins[idx]
                obj["denom"] = rc.get("denom")
                obj["group"] = rc.get("group")
            if obj["denom"] is not None and obj["group"] is None:
                obj["group"] = GROUP_OF_DENOM[obj["denom"]]
            objs.append(obj)
        out[stem] = objs
    return out


def propagate_denoms(
    labels_by_stem: dict[str, list[Detection]],
    reference_denoms: dict[int, int],
) -> dict[str, list[Detection]]:
    """Fill reference denominations into already-placed coins (non-destructive).

    Unlike :func:`propagate`, this **preserves** the current per-stem coins
    (positions, radii, manual additions/deletions) and only updates the
    ``denom``/``group`` of coins whose ``id`` matches a reference denomination.

    Use this after the user has verified / corrected the circles in the other
    images so propagation never resets their edits — it only copies the
    reference's denominations onto the matching coin instances.
    """
    out: dict[str, list[Detection]] = {}
    for stem, dets in labels_by_stem.items():
        new_dets: list[Detection] = []
        for d in dets:
            if d.id is not None and d.id in reference_denoms:
                denom = reference_denoms[d.id]
                d = Detection(
                    cx=d.cx,
                    cy=d.cy,
                    r=d.r,
                    confidence=d.confidence,
                    group=GROUP_OF_DENOM[denom],
                    denom=denom,
                    id=d.id,
                    source=d.source,
                )
            new_dets.append(d)
        out[stem] = new_dets
    return out


# --------------------------------------------------------------------------- #
# Re-match (re-run correspondence without re-detecting coins)
# --------------------------------------------------------------------------- #


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography ``H`` to an ``Nx2`` point array (pixel coords)."""
    pts = np.asarray(pts, dtype=np.float64)
    q = H @ np.c_[pts, np.ones(len(pts))].T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:2] / q[2]
    return out.T


def _greedy_match(src_pts: np.ndarray, dst_pts: np.ndarray) -> list[tuple[int, int]]:
    """Nearest-neighbour, one-to-one assignment of ``src_pts`` -> ``dst_pts``.

    No distance threshold — used only to seed the transform fit. Returns a list
    of ``(src_idx, dst_idx)`` pairs.
    """
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for i, p in enumerate(src_pts):
        d = np.hypot(dst_pts[:, 0] - p[0], dst_pts[:, 1] - p[1])
        for j in np.argsort(d):
            if j not in used:
                used.add(j)
                pairs.append((i, int(j)))
                break
    return pairs


def _estimate_view_homography(
    ref_pts: np.ndarray,
    ref_radii: np.ndarray,
    tgt_pts: np.ndarray,
    tgt_radii: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Estimate a reference→target projective transform from two point sets.

    Unlike SIFT-based correspondence this uses the **known** coin positions: we
    assume the same layout with no rotation, so an initial similarity (scale from
    the median radius ratio + translation from the centroids) already aligns the
    views closely. Greedy nearest-neighbour matching then gives correspondences,
    and a RANSAC homography (``cv2.findHomography``) refines it to capture the
    small perspective difference between the photos.

    Returns ``(H, inliers)``; ``H`` is ``None`` when fewer than 4 point
    correspondences could be established.
    """
    if len(ref_pts) < 4 or len(tgt_pts) < 4:
        return None, 0
    scale = float(np.median(tgt_radii / np.maximum(ref_radii, 1e-6)))
    t = tgt_pts.mean(0) - scale * ref_pts.mean(0)
    H = np.array([[scale, 0.0, t[0]], [0.0, scale, t[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    for _ in range(3):
        mapped = _apply_homography(H, ref_pts)
        pairs = _greedy_match(mapped, tgt_pts)
        if len(pairs) < 4:
            return None, len(pairs)
        src = ref_pts[[i for i, _ in pairs]].astype(np.float32).reshape(-1, 1, 2)
        dst = tgt_pts[[j for _, j in pairs]].astype(np.float32).reshape(-1, 1, 2)
        H2, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
        if H2 is None:
            return None, 0
        H = H2
    # Final projection to count how many reference coins land on a target circle.
    mapped = _apply_homography(H, ref_pts)
    return H, len(_greedy_match(mapped, tgt_pts))


def _projected_radius_under(H: np.ndarray, cx: float, cy: float, r: float) -> float:
    """Radius of a reference coin projected through ``H`` (pixel space)."""
    p1 = _apply_homography(H, np.array([[cx, cy]]))[0]
    p2 = _apply_homography(H, np.array([[cx + r, cy]]))[0]
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def _assign_ids(
    reference_dets: list[Detection],
    target_dets: list[Detection],
    H: np.ndarray,
    snap_tol_frac: float,
) -> tuple[list[Detection], int]:
    """Project reference coins through ``H`` and snap them onto target circles.

    For each reference coin that carries an ``id`` and a ``denom``, its center is
    projected into the target and snapped to the nearest existing circle within
    ``snap_tol_frac`` of the projected radius. The matched circle's ``id`` /
    ``denom`` / ``group`` are (over)written from the reference coin — this is a
    re-match, so on a not-done image stale or wrong assignments from an earlier
    pass are corrected. Circles with no nearby reference coin are left as-is.
    Returns ``(updated_detections, num_assigned)``.
    """
    snap = MATCH_TOLERANCE_FRAC if snap_tol_frac is None else snap_tol_frac
    out: list[Detection] = list(target_dets)
    used: set[int] = set()
    updated = 0
    for rd in reference_dets:
        if rd.id is None or rd.denom is None:
            continue
        px, py = _apply_homography(H, np.array([[rd.cx, rd.cy]]))[0]
        pr = max(MIN_PROJECTED_RADIUS_FRAC * rd.r, _projected_radius_under(H, rd.cx, rd.cy, rd.r))
        tol = snap * pr
        best: int | None = None
        best_dist = float("inf")
        for di, det in enumerate(out):
            if di in used:
                continue
            dist = float(np.hypot(det.cx - px, det.cy - py))
            if dist <= tol and dist < best_dist:
                best, best_dist = di, dist
        if best is None:
            continue
        td = out[best]
        used.add(best)
        out[best] = Detection(
            cx=td.cx,
            cy=td.cy,
            r=td.r,
            confidence=td.confidence,
            group=GROUP_OF_DENOM[rd.denom],
            denom=rd.denom,
            id=rd.id,
            source=td.source,
        )
        updated += 1
    return out, updated


def rematch_views(
    reference_dets: list[Detection],
    target_dets: list[Detection],
    snap_tol_frac: float | None = None,
) -> tuple[list[Detection], int]:
    """Re-assign reference ids/denominations to an image's existing circles.

    Uses the known circle positions to fit the reference→target transform (no
    coin re-detection, no image features): an initial similarity + greedy match +
    RANSAC homography, then each reference coin is projected and snapped to the
    nearest target circle within ``snap_tol_frac`` of the projected radius.

    Returns ``(updated_detections, num_assigned)``.
    """
    out: list[Detection] = list(target_dets)
    if not reference_dets or not out:
        return out, 0
    ref_pts = np.array([[d.cx, d.cy] for d in reference_dets])
    ref_radii = np.array([d.r for d in reference_dets])
    tgt_pts = np.array([[d.cx, d.cy] for d in out])
    tgt_radii = np.array([d.r for d in out])
    H, _ = _estimate_view_homography(ref_pts, ref_radii, tgt_pts, tgt_radii)
    if H is None:
        return out, 0
    return _assign_ids(reference_dets, out, H, snap_tol_frac)


def rematch_scene(
    scene_id: str,
    stems: list[str],
    reference: str,
    labels_by_stem: dict[str, list[Detection]],
    done_stems: set[str] | None = None,
    snap_tol_frac: float | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, list[Detection]], int, int]:
    """Re-run correspondence matching on non-done images **without re-detecting**.

    For each stem that is not the reference and is not marked done, this fits the
    reference→stem transform from the **known circle positions** (no SIFT, no
    image loading) and re-assigns reference ids/denominations onto the existing
    circles via :func:`rematch_views`. Circles may have been moved slightly; they
    are snapped to the nearest projected reference coin within ``snap_tol_frac``
    of the projected radius. On a not-done image stale assignments are corrected.

    The reference stem and done stems are returned unchanged. Returns
    ``(updated_labels, num_assigned, num_skipped)`` where ``num_skipped`` counts
    stems that had circles but could not be assigned any reference coin (no
    transform could be fitted, or no circle fell within snapping tolerance).
    """
    if reference not in labels_by_stem:
        raise ValueError(f"reference '{reference}' has no working labels")
    reference_dets = labels_by_stem[reference]
    done_stems = set(done_stems or ())
    out: dict[str, list[Detection]] = {stem: list(dets) for stem, dets in labels_by_stem.items()}
    targets = [s for s in stems if s != reference and s not in done_stems]
    total = len(targets)
    processed = 0
    matched = 0
    skipped = 0
    for stem in targets:
        tgt = out[stem]
        processed += 1
        new_dets, n = rematch_views(reference_dets, tgt, snap_tol_frac)
        out[stem] = new_dets
        if n == 0 and tgt:
            skipped += 1
        matched += n
        if on_progress:
            on_progress(processed, total, stem)
    return out, matched, skipped
