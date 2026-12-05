"""FastAPI backend for the coin labeling web app.

Serves the canvas frontend (``app/static/``) and a small JSON API that runs
circle detection + color pre-classification on the custom dataset, and saves /
exports the human-corrected labels.

Run with::

    cd dataset-app && uv run uvicorn app.server:app --reload

The app works on ``datasets/custom-coin-ds`` by default:
* raw photos in ``datasets/custom-coin-ds/raw-images/``,
* in-progress labels in ``dataset-app/data/labels/<stem>.json``,
* the exported YOLO dataset goes back to ``datasets/custom-coin-ds/``.
"""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from app.core.cache import DetectionCache, SceneCache, config_hash
from app.core.color import ColorConfig, classify_group
from app.core.correspondence import (
    MATCH_TOLERANCE_FRAC,
    SceneResult,
    analyze_scene,
    propagate,
    propagate_denoms,
    rematch_scene,
    suggest_scenes,
)
from app.core.detection import DetectionConfig, crop_circle, detect_coins
from app.core.evaluate import load_rgb
from app.core.labels import (
    DENOMS_IN_GROUP,
    GROUP_OF_DENOM,
    Detection,
    export_dataset,
    read_working_state,
    write_working_state,
    write_working_state_if_not_done,
)

app = FastAPI(title="Coin Labeling Tool")

# --- Paths ------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent          # dataset-app/app
REPO_ROOT = APP_DIR.parents[1]                     # repo root
CUSTOM_DS = REPO_ROOT / "datasets" / "custom-coin-ds"
RAW_IMAGES = CUSTOM_DS / "raw-images"
WORKING_LABELS = APP_DIR.parent / "data" / "labels"
DEFAULT_CONFIG = APP_DIR.parent / "configs" / "custom.json"
STATIC_DIR = APP_DIR / "static"
DATA_DIR = APP_DIR.parent / "data"
CACHE_DIR = DATA_DIR / "cache"
SCENES_FILE = DATA_DIR / "scenes.json"


def _load_configs() -> tuple[DetectionConfig, ColorConfig]:
    detection = DetectionConfig()
    color = ColorConfig()
    if DEFAULT_CONFIG.exists():
        raw = json.loads(DEFAULT_CONFIG.read_text())
        detection = DetectionConfig(**raw.get("detection", {}))
        color = ColorConfig(**raw.get("color", {}))
    return detection, color


# --- Request/response models -------------------------------------------------


class CoinIn(BaseModel):
    cx: float
    cy: float
    r: float
    confidence: float = 1.0
    group: str | None = None
    denom: int | None = None
    id: int | None = None
    source: str | None = None


class LabelsIn(BaseModel):
    done: bool = False
    objects: list[CoinIn]


class ExportIn(BaseModel):
    copy_images: bool = False
    include_undone: bool = False


class SceneIn(BaseModel):
    scenes: list[dict]


class PropagateIn(BaseModel):
    reference_stem: str
    reference_denoms: dict[int, int]


class AnalyzeIn(BaseModel):
    #: stem -> list of rough {cx, cy, r} annotations used to refine detection.
    #: For a covered stem the rough set replaces the detector's circles.
    rough: dict[str, list[dict]] | None = None


class RematchIn(BaseModel):
    #: Snap tolerance as a fraction of the projected coin radius (the "may be
    #: slightly moved, but only by this factor" bound). Defaults to the matching
    #: tolerance used during analysis.
    snap_tol_frac: float | None = None


class MarkDoneIn(BaseModel):
    done: bool = True


# --- Scene persistence ------------------------------------------------------


def _read_scenes() -> list[dict]:
    if not SCENES_FILE.exists():
        return []
    try:
        return json.loads(SCENES_FILE.read_text()).get("scenes", [])
    except (json.JSONDecodeError, OSError):
        return []


def _write_scenes(scenes: list[dict]) -> None:
    SCENES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCENES_FILE.write_text(json.dumps({"scenes": scenes}, indent=2) + "\n")


def _find_scene(scene_id: str) -> dict:
    for s in _read_scenes():
        if str(s["id"]) == str(scene_id):
            return s
    raise HTTPException(status_code=404, detail=f"no scene '{scene_id}'")


# --- Scene-analysis job registry ------------------------------------------
#
# Scene analysis is slow (feature extraction + matching on every image), so we
# run it on a background thread and expose a polling endpoint so the frontend
# can show live progress (e.g. "analyzed 5/12 images").


@dataclass
class AnalysisJob:
    job_id: str
    scene_id: str
    total: int
    status: str = "pending"  # pending | running | done | error
    done: int = 0
    current_stem: str = ""
    started: float = 0.0
    finished: float | None = None
    stats: dict | None = None
    result: dict | None = None
    error: str | None = None


_analysis_jobs: dict[str, AnalysisJob] = {}
_jobs_lock = threading.Lock()


# --- Static ---------------------------------------------------------------


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# --- Dataset listing -------------------------------------------------------


def _list_images() -> list[dict]:
    images: list[dict] = []
    if not RAW_IMAGES.is_dir():
        return images
    for path in sorted(RAW_IMAGES.glob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        stem = path.stem
        label_path = WORKING_LABELS / f"{stem}.json"
        n_coins = 0
        n_classified = 0
        done = False
        status = "unlabeled"
        if label_path.exists():
            dets, done = read_working_state(label_path)
            n_coins = len(dets)
            n_classified = sum(1 for d in dets if d.denom is not None)
            if done:
                status = "done"
            elif n_coins:
                status = "in-progress"
        images.append(
            {
                "stem": stem,
                "file": path.name,
                "status": status,
                "done": done,
                "n_coins": n_coins,
                "n_classified": n_classified,
            }
        )
    return images


@app.get("/api/dataset")
def dataset() -> JSONResponse:
    detection, color = _load_configs()
    return JSONResponse(
        {
            "root": str(CUSTOM_DS),
            "raw_images": str(RAW_IMAGES),
            "n_images": len(_list_images()),
            "images": _list_images(),
            "groups": {
                "copper": DENOMS_IN_GROUP["copper"],
                "gold": DENOMS_IN_GROUP["gold"],
                "bimetallic": DENOMS_IN_GROUP["bimetallic"],
            },
            "config": {
                "detection": detection.__dict__,
                "color": color.__dict__,
            },
        }
    )


# --- Images ----------------------------------------------------------------


def _find_raw(stem: str) -> Path:
    for candidate in RAW_IMAGES.glob(f"{stem}.*"):
        if candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return candidate
    raise HTTPException(status_code=404, detail=f"no image with stem '{stem}'")


def _image_response(path: Path):
    """Serve the image with EXIF orientation baked in.

    ``load_rgb`` applies EXIF orientation before detection, so the pixels shown
    in the browser must match that oriented space. Browsers *usually* honour the
    EXIF orientation tag themselves, but re-encoding the rotated images (and
    stripping the tag) makes it deterministic regardless of the browser's EXIF
    handling. Images without a rotation tag are served as-is (no re-encode).
    """
    with Image.open(path) as im:
        if im.getexif().get(274, 1) == 1:  # Orientation = normal
            return FileResponse(path)
        oriented = ImageOps.exif_transpose(im)
        buf = io.BytesIO()
        oriented.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.get("/api/images/{stem}")
def image(stem: str) -> Response:
    return _image_response(_find_raw(stem))


@app.get("/api/images/{stem}/detections")
def detections(stem: str) -> JSONResponse:
    path = _find_raw(stem)
    detection, color = _load_configs()
    cached = DetectionCache(CACHE_DIR).get(stem, path, detection, color)
    if cached is not None:
        return JSONResponse({"stem": stem, "source": "detection", **cached})
    rgb = load_rgb(path)
    dets = detect_coins(rgb, detection)
    for det in dets:
        det.group = classify_group(crop_circle(rgb, det.cx, det.cy, det.r), color)
    h, w = rgb.shape[:2]
    DetectionCache(CACHE_DIR).put(stem, path, detection, color, w, h, dets)
    return JSONResponse(
        {
            "stem": stem,
            "width": w,
            "height": h,
            "source": "detection",
            "objects": [d.to_dict() for d in dets],
        }
    )


@app.get("/api/images/{stem}/labels")
def labels(stem: str) -> JSONResponse:
    path = _find_raw(stem)
    rgb = load_rgb(path)
    h, w = rgb.shape[:2]
    label_path = WORKING_LABELS / f"{stem}.json"
    exists = label_path.exists()
    dets, done = read_working_state(label_path)
    return JSONResponse(
        {
            "stem": stem,
            "width": w,
            "height": h,
            "source": "labels",
            "exists": exists,
            "done": done,
            "objects": [d.to_dict() for d in dets],
        }
    )


@app.post("/api/images/{stem}/labels")
def save_labels(stem: str, payload: LabelsIn) -> JSONResponse:
    # Validate stems / denominations before persisting.
    _find_raw(stem)
    dets: list[Detection] = []
    for obj in payload.objects:
        if obj.denom is not None and obj.denom not in GROUP_OF_DENOM:
            raise HTTPException(status_code=400, detail=f"unknown denomination {obj.denom}")
        det = Detection(
            cx=obj.cx,
            cy=obj.cy,
            r=obj.r,
            confidence=obj.confidence,
            group=obj.group,
            denom=obj.denom,
            id=obj.id,
            source=obj.source,
        )
        if det.denom is not None:
            det.group = GROUP_OF_DENOM[det.denom]
        dets.append(det)
    write_working_state(WORKING_LABELS / f"{stem}.json", dets, payload.done)
    return JSONResponse({"saved": len(dets), "stem": stem, "done": payload.done})


@app.post("/api/images/{stem}/done")
def mark_done(stem: str, payload: MarkDoneIn | None = None) -> JSONResponse:
    """Set (or clear) an image's ``done`` flag.

    A body ``{"done": false}`` unmarks the image as done; ``true`` (or no body)
    marks it done.
    """
    _find_raw(stem)
    done = payload.done if payload is not None else True
    path = WORKING_LABELS / f"{stem}.json"
    dets, _ = read_working_state(path)
    write_working_state(path, dets, done)
    return JSONResponse({"stem": stem, "done": done})


@app.post("/api/export")
def do_export(payload: ExportIn | None = None) -> JSONResponse:
    copy_images = bool(payload and payload.copy_images)
    include_undone = bool(payload and payload.include_undone)
    summary = export_dataset(
        RAW_IMAGES, WORKING_LABELS, CUSTOM_DS, copy_images=copy_images, include_undone=include_undone
    )
    return JSONResponse(
        {
            "out": str(CUSTOM_DS),
            "summary": summary,
            "images_symlinked": not copy_images,
        }
    )


# --- Scenes -----------------------------------------------------------------


@app.get("/api/scenes")
def scenes() -> JSONResponse:
    stems = [img["stem"] for img in _list_images()]
    suggested = suggest_scenes(stems)
    confirmed = _read_scenes()
    # Seed the confirmed grouping from the suggestion on first use so the user
    # can confirm/merge/split and then analyze immediately.
    if not confirmed and suggested:
        confirmed = [{"id": str(i), "stems": s, "reference": s[0]} for i, s in enumerate(suggested)]
        _write_scenes(confirmed)
    return JSONResponse({"suggested": suggested, "confirmed": confirmed})


@app.post("/api/scenes")
def save_scenes(payload: SceneIn) -> JSONResponse:
    scenes = payload.scenes
    for s in scenes:
        if not s.get("stems"):
            raise HTTPException(status_code=400, detail="scene has no stems")
        ref = s.get("reference")
        if ref not in s["stems"]:
            s["reference"] = s["stems"][0]
        s["id"] = str(s.get("id", s["stems"][0]))
    _write_scenes(scenes)
    return JSONResponse({"saved": len(scenes), "scenes": scenes})


@app.post("/api/scenes/{scene_id}/analyze")
def analyze_scene_endpoint(scene_id: str, payload: AnalyzeIn | None = None) -> JSONResponse:
    """Start a background scene-analysis job; returns ``{job_id, total}``.

    The caller polls ``GET /api/jobs/{job_id}`` for live progress. The job
    detects + corresponds every image, writes the baseline per-stem objects
    (with ids) to the working labels, and caches the result.

    ``payload.rough`` (optional) maps a stem to a list of ``{cx, cy, r}`` rough
    annotations; for covered stems the rough set replaces the detector's circles
    and each one is refined to the nearest detection (see
    :func:`app.core.correspondence._refine_with_rough`).
    """
    scene = _find_scene(scene_id)
    detection, color = _load_configs()
    cfg_hash = config_hash(detection, color)
    rough_labels = payload.rough if payload else None

    # Seed reference denominations from the reference's working labels (if any).
    reference_labels = None
    ref_path = WORKING_LABELS / f"{scene['reference']}.json"
    if ref_path.exists():
        dets, _ = read_working_state(ref_path)
        if dets:
            reference_labels = [d.to_dict() for d in dets]

    job = AnalysisJob(
        job_id=f"job-{uuid.uuid4().hex[:10]}",
        scene_id=scene_id,
        total=len(scene["stems"]),
        started=time.time(),
    )
    with _jobs_lock:
        _analysis_jobs[job.job_id] = job

    def on_progress(done: int, total: int, stem: str) -> None:
        job.done = done
        job.current_stem = stem
        job.status = "running"

    def run() -> None:
        job.status = "running"
        try:
            result = analyze_scene(
                scene_id,
                scene["stems"],
                scene["reference"],
                RAW_IMAGES,
                detection,
                color,
                cfg_hash,
                reference_labels=reference_labels,
                on_progress=on_progress,
                rough_labels=rough_labels,
            )
            # Write the baseline per-stem objects (with ids) so the ids survive a
            # refresh; preserve each image's `done` flag. Images already marked
            # `done` are never overwritten — their labels are treated as final.
            ref_denoms = {
                idx: rc["denom"] for idx, rc in enumerate(result.reference_coins) if rc.get("denom") is not None
            }
            objs_by_stem = propagate(result, ref_denoms)
            skipped_done = 0
            for stem, objs in objs_by_stem.items():
                written = write_working_state_if_not_done(
                    WORKING_LABELS / f"{stem}.json", [Detection.from_dict(o) for o in objs]
                )
                if not written:
                    skipped_done += 1

            SceneCache(CACHE_DIR).put(scene_id, result.to_dict())
            job.result = result.to_dict()
            job.stats = {**result.stats, "skipped_done": skipped_done}
            job.status = "done"
            job.finished = time.time()
            print(
                f"[analyze] scene {scene_id} done in {job.finished - job.started:.1f}s "
                f"({job.stats})"
            )
        except Exception as exc:  # noqa: BLE001
            job.status = "error"
            job.error = str(exc)
            job.finished = time.time()
            print(f"[analyze] scene {scene_id} failed: {exc}")

    threading.Thread(target=run, daemon=True).start()
    return JSONResponse({"job_id": job.job_id, "scene_id": scene_id, "total": job.total})


@app.get("/api/scenes/{scene_id}/result")
def scene_result(scene_id: str) -> JSONResponse:
    """Return the cached analysis result (incl. homographies, per-coin ellipses
    and cross-view support) so the frontend can restore it after a reload."""
    data = SceneCache(CACHE_DIR).get(scene_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"scene '{scene_id}' has not been analyzed yet")
    return JSONResponse(data)


@app.post("/api/scenes/{scene_id}/rematch")
def rematch_endpoint(scene_id: str, payload: RematchIn | None = None) -> JSONResponse:
    """Re-run correspondence matching on the scene's **not-done** images without
    re-detecting coins.

    Uses each image's **known circle positions** to fit the reference→image
    transform (no SIFT, no image features) and re-assigns reference
    ids/denominations onto the existing circles, snapping to the nearest projected
    reference coin within ``snap_tol_frac`` of the projected radius (default: the
    analysis matching tolerance). Runs as a background job
    (``GET /api/jobs/{job_id}``) and writes the updated labels back.
    """
    scene = _find_scene(scene_id)
    snap_tol_frac = payload.snap_tol_frac if payload and payload.snap_tol_frac is not None else None

    labels_by_stem: dict[str, list[Detection]] = {}
    done_stems: set[str] = set()
    for stem in scene["stems"]:
        dets, done = read_working_state(WORKING_LABELS / f"{stem}.json")
        labels_by_stem[stem] = dets
        if done:
            done_stems.add(stem)

    targets = [s for s in scene["stems"] if s != scene["reference"] and s not in done_stems]

    job = AnalysisJob(
        job_id=f"job-{uuid.uuid4().hex[:10]}",
        scene_id=scene_id,
        total=len(targets),
        started=time.time(),
    )
    with _jobs_lock:
        _analysis_jobs[job.job_id] = job

    def on_progress(done: int, total: int, stem: str) -> None:
        job.done = done
        job.current_stem = stem
        job.status = "running"

    def run() -> None:
        job.status = "running"
        try:
            updated, matched, skipped = rematch_scene(
                scene_id,
                scene["stems"],
                scene["reference"],
                labels_by_stem,
                done_stems=done_stems,
                snap_tol_frac=snap_tol_frac if snap_tol_frac is not None else MATCH_TOLERANCE_FRAC,
                on_progress=on_progress,
            )
            for stem, dets in updated.items():
                # Never overwrite a `done` image's labels, even though the
                # re-match already excluded done stems from its targets.
                write_working_state_if_not_done(WORKING_LABELS / f"{stem}.json", dets)
            job.stats = {"matched": matched, "skipped": skipped}
            job.result = {"stem_objects": {stem: [d.to_dict() for d in dets] for stem, dets in updated.items()}}
            job.status = "done"
            job.finished = time.time()
            print(
                f"[rematch] scene {scene_id} done in {job.finished - job.started:.1f}s "
                f"(assigned {matched}, skipped {skipped})"
            )
        except Exception as exc:  # noqa: BLE001
            job.status = "error"
            job.error = str(exc)
            job.finished = time.time()
            print(f"[rematch] scene {scene_id} failed: {exc}")

    threading.Thread(target=run, daemon=True).start()
    return JSONResponse({"job_id": job.job_id, "scene_id": scene_id, "total": job.total})


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    with _jobs_lock:
        job = _analysis_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job '{job_id}'")
    return JSONResponse(
        {
            "job_id": job.job_id,
            "scene_id": job.scene_id,
            "status": job.status,
            "total": job.total,
            "done": job.done,
            "current_stem": job.current_stem,
            "stats": job.stats,
            "error": job.error,
            "result": job.result,
        }
    )


@app.post("/api/scenes/{scene_id}/propagate")
def propagate_endpoint(scene_id: str, payload: PropagateIn) -> JSONResponse:
    """Copy reference denominations onto the scene's matched coins.

    Operates on each image's **current** working labels (the circles the user
    has already verified/corrected) and only updates the ``denom``/``group`` of
    coins whose ``id`` matches a reference denomination. Manual edits (moved,
    added, deleted circles) are preserved.
    """
    scene = _find_scene(scene_id)
    labels_by_stem: dict[str, list[Detection]] = {}
    for stem in scene["stems"]:
        dets, _ = read_working_state(WORKING_LABELS / f"{stem}.json")
        labels_by_stem[stem] = dets

    updated = propagate_denoms(labels_by_stem, payload.reference_denoms)
    skipped_done = 0
    for stem, dets in updated.items():
        # Never overwrite a `done` image's labels — the human's denominations
        # on finished images are treated as final.
        if not write_working_state_if_not_done(WORKING_LABELS / f"{stem}.json", dets):
            skipped_done += 1
    return JSONResponse(
        {
            "scene_id": scene_id,
            "stem_objects": {stem: [d.to_dict() for d in dets] for stem, dets in updated.items()},
            "skipped_done": skipped_done,
        }
    )


# Serve static assets (app.js, style.css) from app/static.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
