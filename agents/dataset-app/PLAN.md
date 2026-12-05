# Dataset App — Labeling Tool Plan

This plan describes a self-contained labeling tool for the **custom coin
dataset** (`datasets/custom-coin-ds`). It detects coins with a classical
approach, pre-classifies them by color into coarse groups, validates the
approach against the already-labeled datasets, and provides a web app to
review, correct, and classify the detections.

> **Decisions locked in with the user:**
> - Webapp stack: **FastAPI + vanilla JS canvas** (no build step).
> - Circle detection: **`opencv-python-headless`** (`cv2.HoughCircles`).
> - Code location: **standalone inside `dataset-app/`** (own `pyproject.toml`,
>   does not touch the training package `src/coin_cntr/`).

---

## 1. Goal

Build a tool that turns raw multi-coin photos into a **labeled YOLO dataset**
that the existing `coin_cntr` training code can consume.

For each raw image the tool must:
1. **Locate** the coins (classical circle detection).
2. **Pre-classify** each coin by color into one of three coarse groups
   (**copper**, **gold**, **1/2 euro / bimetallic**).
3. Present everything in a **web app** where a human reviews the detections,
   corrects the circles, and assigns the exact **denomination** (1 of 8).
4. **Export** the corrected labels as YOLO (`class cx cy w h`, normalized) into
   `datasets/custom-coin-ds/` so it works with `SingleCoinDataset` /
   `RawMultiCoinSegmentationDataset` unchanged.

The detection + color classification is first **validated against the
pre-labeled datasets** (`datasets/euro-coins-dataset`,
`datasets/euro-coin-detection-tfngl`) so the pre-fill is trustworthy before we
rely on it for labeling.

**v2 workflow (see §11):** because the custom photos are consecutive shots of the
same coin layout from different angles, the tool additionally groups them into
**scenes**, runs **cross-view correspondence**, and lets the user label only one
**reference** image per scene — denominations propagate to the other images and
detection is improved (missed coins added, spurious coins flagged). The user then
only verifies circles and coin-id matches.

---

## 2. Data & conventions

### Source (to be labeled)
- `datasets/custom-coin-ds/raw-images/` — **69** multi-coin JPGs, **4000×3000**,
  coins on a light-gray surface (well separated, no overlap).

### Pre-labeled datasets (for testing the detector / classifier)
| Dataset | Layout | Label format | Class ordering |
|---------|--------|--------------|----------------|
| `datasets/euro-coins-dataset` | `images/` + `labels/` (raw YOLO, no splits), 150 imgs, 336 coins | `class cx cy w h` (normalized) | canonical: `0=1c,1=2c,2=5c,3=10c,4=20c,5=50c,6=100c,7=200c` |
| `datasets/euro-coin-detection-tfngl` | `train/valid/test` each with `images/` + `labelTxt/` (Roboflow **OBB**) | `x1 y1 x2 y2 x3 y3 x4 y4 class 0` (pixel corners) | `data.yaml` names `['1','10','100','2','20','200','5','50']` → must be re-mapped to canonical index by **denomination in cents** |

For evaluation we always convert a ground-truth object to **canonical
denomination (cents)**, then to a **group**:

| Group | Cents | Canonical class indices |
|-------|-------|-------------------------|
| `copper` | 1, 2, 5 | 0, 1, 2 |
| `gold` | 10, 20, 50 | 3, 4, 5 |
| `bimetallic` ("1/2 euro") | 100, 200 | 6, 7 |

This group mapping is what the color classifier predicts; the webapp lets the
human pick the exact denomination within (or outside) the predicted group.

### Output label format
Plain YOLO, one line per coin, normalized `class cx cy w h`:
```
3 0.512345 0.482321 0.091234 0.121234
```
A detected circle `(cx, cy, r)` becomes the box `w = h = 2r` in pixels, then
normalized by the image width/height. Stems are the raw-image filenames
(`20261205_001532`).

---

## 3. Architecture

Two layers, both in `dataset-app/`:

- **`app/core/`** — reusable, dependency-light logic (no web server needed):
  - `detection.py` — `detect_coins(image) -> list[Detection]`
  - `color.py` — `classify_group(crop) -> str` (copper / gold / bimetallic)
  - `labels.py` — `Detection` dataclass, YOLO read/write, group↔denom mapping,
    dataset path helpers, export to `datasets/custom-coin-ds`.
  - `evaluate.py` — run detection + color over a pre-labeled dataset and report
    metrics.
  - `correspondence.py` *(v2)* — scene grouping, cross-view homography + feature
    matching, denomination propagation, and detection improvement.
  - `cache.py` *(v2)* — on-disk cache for detection/color results and scene
    analysis (keyed by image mtime + config hash).
- **`app/server.py`** + **`app/static/`** — the FastAPI web app and the canvas
  frontend. It imports `app/core`.

### Directory layout
```
dataset-app/
├── README.md                 # how to run webapp, test harness, export
├── pyproject.toml            # standalone deps (see §7)
├── app/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── detection.py      # detect_coins()
│   │   ├── color.py          # classify_group()
│   │   ├── labels.py         # Detection, YOLO IO, group map, export
│   │   ├── evaluate.py       # evaluate_dataset() -> metrics
│   │   ├── correspondence.py # (v2) scene grouping + cross-view matching
│   │   └── cache.py          # (v2) on-disk detection/scene result cache
│   ├── cli.py                # `python -m app.cli <cmd>` (detect / test / export)
│   ├── server.py             # FastAPI app + endpoints
│   └── static/
│       ├── index.html        # canvas annotation UI
│       ├── app.js
│       └── style.css
└── data/                     # git-ignored working dir
    ├── labels/<stem>.json    # working labels (done flag + objects)
    ├── cache/                # (v2) detection/scene result cache
    └── scenes.json           # (v2) confirmed scene grouping
```

---

## 4. Component design

### 4.1 Circle detection — `app/core/detection.py`

Classical **Hough circle** detection via `cv2.HoughCircles`, with parameters
derived from image size so it works at any resolution (4000×3000 custom,
720×960 euro):

1. Grayscale + `cv2.GaussianBlur` (kernel ~ `(9,9)`).
2. `cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, param1=100, param2=25
   (custom) / 40 (labeled datasets), minDist=0.08*min_dim,
   minRadius=0.03*min_dim, maxRadius=0.15*min_dim)` — all radii/distances are
   **fractions of the image min dimension**, so the same config works at any
   resolution (4000×3000 custom, 720×960 euro).
3. Filter results:
   - Drop circles whose center is too close to the image border (configurable).
   - Drop circles whose interior is "background-like" (low color variance / near
     the surface color) — a quick false-positive rejection.
   - **Edge-support filter**: sample the Sobel gradient magnitude along the
     circumference; real coins have a sharp continuous edge (high mean
     gradient), spurious/spanning circles score low. This cleanly removes the
     "spanning" false circles that `param2=25` lets through on the dull custom
     images.
   - **Center-distance NMS**: suppress a circle whose centre lies within the
     kept circle's radius (merges the concentric duplicates HoughCircles emits).
4. Return `Detection(cx, cy, r, confidence)`.

Parameters are exposed as a `DetectionConfig` dataclass so they can be tuned
from the test harness / CLI. `param2` is the main knob: lower it to catch dull
coins, higher to reject busy-background false positives, hence the per-dataset
config files (§6).

### 4.2 Color pre-classification — `app/core/color.py`

Input: the **pixel crop** of a coin (already a circle region). Output: one of
`copper`, `gold`, `bimetallic`.

The classifier uses **relative, lighting-robust** features over the interior
disk (no absolute hue thresholds, which shift with warm/dim lighting and coin
oxidation):

1. **Copper vs. gold** — `redness - yellowness = mean(R-G) - mean(G-B)` over the
   interior disk. Copper is redder (positive), gold is yellower (negative).
   Comparing two channels of the *same* crop makes it robust to lighting.
2. **Bimetallic** — the most robust cue is **radial saturation contrast**:
   `|sat(centre) - sat(ring)|`. A bimetallic coin has a silver region (centre or
   ring) whose saturation differs strongly from the gold region, while
   copper/gold coins are radially uniform. This holds even when the silver is
   warm/dark (oxidised), so it transfers across lighting and wear. A fallback is
   the fraction of low-saturation (bright silver) pixels.

Decision order:
   - bimetallic if `sat_contrast ≥ threshold` **or** `frac_lowsat ≥ threshold`
     (checked first, because a bimetallic coin's gold ring can be copper-toned
     and would otherwise trip the copper rule),
   - copper if `redness - yellowness ≥ margin`,
   - else gold.

Thresholds live in a `ColorConfig` dataclass and are **tuned against the
pre-labeled datasets** (§6) before being used as the app's default.

### 4.3 Label IO — `app/core/labels.py`

- `Detection` dataclass: `cx, cy, r, confidence`, plus a `group` (from color)
  and an optional `denom` (canonical cents) set by the human.
- `GROUP_OF_DENOM` / `DENOMS_IN_GROUP` maps (see §2).
- `read_yolo_labels(labels_path) -> list[YoloObject]` and
  `write_yolo_labels(path, objects)` (plain `class cx cy w h`).
- **Working-label IO** — `read_working_labels` / `write_working_labels` store
  the full editing state as **JSON** (`dataset-app/data/labels/<stem>.json`),
  because a plain YOLO line cannot represent an unclassified coin (`denom=None`)
  or the exact circle geometry.
- `detection_to_yolo(det, img_w, img_h)` → normalized box.
- `load_ground_truth(dataset_root, *, obb=False)` → per-image ground-truth
  objects (canonical denomination). Handles both raw YOLO and Roboflow OBB
  (mapping OBB class → `data.yaml` name → cents).
- `export_dataset(root, labels_dir, out_root, *, copy_images)` → reads the JSON
  working labels and writes `images/` + `labels/` under `out_root` (default
  `datasets/custom-coin-ds`). Coins with no denomination are dropped.
  `images/` is a **symlink** to `raw-images/` by default (avoids duplicating
  ~170 MB); `--copy` copies instead.

### 4.4 Evaluation — `app/core/evaluate.py`

`evaluate_dataset(root, *, obb=False, config) -> Metrics`:
1. For each image: run `detect_coins`, then for each detection compute the
   interior crop and `classify_group`.
2. **Detection metrics** — match detections to ground-truth boxes. A detection
   matches a GT box if its center lies inside the (axis-aligned) box and
   `|2r - box_diag| / box_diag < tol` (or IoU ≥ 0.5). Report precision/recall
   and mean center error.
3. **Classification metrics** — for matched detections, compare predicted group
   vs GT group (denom→group). Report overall accuracy plus a 3×3 confusion
   matrix (copper/gold/bimetallic) and per-group precision/recall.

Output is printed as a table and saved as JSON (optional `--json out.json`).

---

## 5. Web app — `app/server.py` + `app/static/`

### 5.1 Backend (FastAPI)

Serves the static frontend and a small JSON API. Default dataset root =
`datasets/custom-coin-ds`.

- `GET  /` → `static/index.html`.
- `GET  /api/dataset` → dataset root, image list with per-image label status
  (labeled / in-progress / unlabeled) and coin counts, plus the group→denoms map
  and the active `DetectionConfig`/`ColorConfig`.
- `GET  /api/images/{stem}` → the image file, **with EXIF orientation baked in**
  (rotated photos are re-encoded and the orientation tag stripped, so the
  browser shows exactly the pixel space detection runs in; no-rotation images
  are served as-is without re-encoding).
- `GET  /api/images/{stem}/detections` → run detection + color classification
  (served from the **on-disk cache** when valid, so re-opening is instant),
  return `{ width, height, objects: [{cx, cy, r, group, confidence, id}] }`
  (coordinates in the oriented pixel space).
- `GET  /api/images/{stem}/labels` → saved working state
  `{ done, objects: [...] }`, or the auto-detections if none saved yet.
- `POST /api/images/{stem}/labels` → **auto-save** the current working state
  (JSON body `{done, objects}`) to the working labels dir; denominations
  validated against `GROUP_OF_DENOM`. Called on a debounce after every edit, so
  the user never has to click Save.
- `POST /api/images/{stem}/done` → *mark done* for an image (sets `done=true`),
  which is what gates export. The frontend `Save` button maps to this.
- `GET  /api/scenes` → the confirmed scene grouping (`data/scenes.json`) plus the
  auto-suggested grouping (by timestamp gap) so the user can confirm/merge/split.
- `POST /api/scenes` → persist the confirmed grouping.
- `POST /api/scenes/{id}/analyze` → run detection + cross-view correspondence for
  one scene; return per-stem objects with coin `id`s, per-stem match stats, and
  the propagated denominations. Result cached on disk.
- `POST /api/scenes/{id}/propagate` → push the reference image's denominations to
  every coin in the scene that shares the same `id`.
- `POST /api/export` → assemble the final dataset (`images/` + `labels/`),
  optional `{copy_images}` body; **only images with `done=true` are exported**.

Working state is stored per-stem in `dataset-app/data/labels/<stem>.json` and is
auto-saved on every change, so nothing is lost on refresh or navigation. The
`done` flag marks an image as finished; export converts only `done` images into
YOLO `.txt` files in the dataset root.

### 5.2 Frontend (vanilla JS canvas)

Single-page, no bundler. Uses the `<canvas>` element at native image resolution
with a zoom/pan wrapper.

- Load the image, draw it, overlay detections as circles.
- **Loading overlay** — a spinner + status text ("Loading image…", "Running
  detection…", "Loading saved labels…") is shown over the canvas while an image
  is fetched/detected, and cleared only for the *current* `loadSeq` (so stale
  responses can't leave a stuck spinner).
- **Circle color by group**: copper = red, gold = yellow, bimetallic = blue;
  selected coin highlighted. Each circle shows its coin **id** (from the scene
  correspondence) when one is set.
- **Interactions**:
  - Click a circle → select it (shows denomination palette).
  - Drag the center → move; drag the rim handle → resize radius.
  - `Add coin` button / `A` → add a new coin (click center, drag for radius).
  - `Del` / button → delete selected coin.
  - Denomination palette (8 buttons: `1c 2c 5c 10c 20c 50c 1€ 2€`) with the
    **predicted group's denominations highlighted**; clicking assigns the
    denomination and colours the circle.
  - `←`/`→` prev/next image.
- **Auto-save** — every edit (move/resize/add/delete/denom) is saved to the
  server on a short debounce (and flushed on navigation), so there is no manual
  Save step. A subtle "saved" tick confirms persistence.
- **`Done` button (was Save)** — marks the current image as finished; done images
  count toward the progress bar and are the only ones exported. `Ctrl+S` marks
  done and advances.
- **Scene panel** — lists the confirmed scenes (with auto-suggested grouping),
  lets the user merge/split, choose the reference image, run "Analyze scene",
  and step through each image to verify circles + ids.
- Progress bar + "done / total" count; "Export dataset" button.

The UI shows the predicted group and denomination as a **suggestion only**; the
human always confirms or overrides. In a scene, denominations come from the
reference image and are shown as **inherited** until verified.

---

## 6. Validation plan (test on pre-labeled datasets)

Run the test harness (`python -m app.cli test`) on both pre-labeled datasets and
iterate on thresholds until metrics are acceptable:

1. **`datasets/euro-coins-dataset`** (canonical YOLO) — primary validation.
   - Target: detection recall ≥ ~0.9 with reasonable precision; group accuracy
     ≥ ~0.85.
2. **`datasets/euro-coin-detection-tfngl`** (OBB) — larger, cross-domain check.
   - Uses `--obb` to read `labelTxt` and map classes via `data.yaml`.

Report per-run: detection precision/recall, group accuracy, confusion matrix.
Tune `DetectionConfig` (radius ranges, `param2`) and `ColorConfig` (margins,
contrast/saturation bounds) based on these numbers. The tuned defaults become
the app's defaults. A `--limit N` flag lets us iterate quickly on a few images.

### Final tuned results (defaults in the app)

Detection parameters are **domain-specific** (busy vs. smooth backgrounds), so
per-dataset config files live in `dataset-app/configs/*.json`:
`custom.json`, `euro-coins.json`, `obb.json`.

| Dataset | Config | Detection P / R | Group accuracy |
|---------|--------|-----------------|----------------|
| `euro-coins-dataset` | `euro-coins.json` | 0.839 / 0.958 | **0.885** (285/322) |
| `euro-coin-detection-tfngl` (OBB, test) | `obb.json` | 0.942 / 0.946 | **0.753** (183/243) |
| `custom-coin-ds` (visual check, 8 coins) | `custom.json` | 8/8 coins | **8/8** groups |

The custom images are heavily oxidised; the saturation-contrast bimetallic cue
and the redness-vs-yellowness copper/gold split transfer well to them (8/8 on
the checked image), whereas the earlier low-saturation-only bimetallic cue
failed (all → gold).

---

## 7. Dependencies

`dataset-app/pyproject.toml` (its own uv project, does **not** modify the
training package's `pyproject.toml`):

```toml
[project]
name = "dataset-app"
requires-python = ">=3.12"
dependencies = [
  "numpy",
  "pillow",
  "opencv-python-headless",
  "fastapi",
  "uvicorn",
]
```

Run with `cd dataset-app && uv sync && uv run uvicorn app.server:app --reload`.

> Note: `uv` must be told to work inside `dataset-app/` (it has its own lock
> file); it will not touch the repo root environment.

---

## 8. Implementation order (milestones)

1. **Scaffold** `dataset-app/` — `pyproject.toml`, package skeleton,
   `app/core/labels.py` (Detection + YOLO IO + group map), empty `README`.
2. **Detection** — `detection.py` with `DetectionConfig`; smoke-test on a couple
   of custom images (visualize circles).
3. **Color** — `color.py` with `ColorConfig`; smoke-test crops.
4. **Evaluation harness** — `evaluate.py` + `app/cli.py test`; run on
   `euro-coins-dataset`, tune thresholds, record metrics.
5. **Backend** — `server.py` endpoints + working-label storage + `export`.
6. **Frontend** — `index.html`/`app.js`/`style.css` (canvas annotation,
   denomination palette, navigation, export).
7. **Export** — `app/cli.py export` and the app's export button; produce a valid
   `datasets/custom-coin-ds/` that loads with the existing `coin_cntr` datasets.
8. **Docs** — `README.md` (run instructions) + update `agents/dataset-app/`.

---

## 9. Risks & open items

- **Hough parameters** are image-size dependent and lighting sensitive. Mitigate
  with auto-scaled params + border/overlap/background filtering, and validate on
  both datasets; add a contour fallback if needed.
- **Copper vs. gold** can blur under warm lighting; **bimetallic** detection
  relies on seeing both gold and silver in the crop. Thresholds are tuned on the
  labeled data; the human in the loop is the safety net.
- **Partially cut coins** at image edges: default to keeping them, configurable
  to drop.
- **Export size**: `images/` symlink vs. copy to avoid duplicating ~170 MB.
- **`uv` workspace**: `dataset-app/` is a separate project; ensure `uv sync`
  inside it, not at the repo root.
- **Class ordering**: the OBB dataset uses a different class order — always map
  through denomination (cents) before comparing, never compare raw indices.
- **EXIF orientation**: some phone photos carry an orientation tag; browsers
  apply it on decode but PIL does not, which would put circles in the wrong
  place. `load_rgb`/`image_size` apply `ImageOps.exif_transpose`, and the image
  endpoint serves rotated photos pre-oriented (tag stripped). The 3 rotated
  custom images (`_001532`, `_001546`, `_001614`) are handled this way; the
  euro/OBB images are all `Orientation=1` so their metrics are unaffected.

---

## 10. Status

All milestones (§8) are implemented and the pipeline is validated:

- **Detection** (`detection.py`): HoughCircles + background rejection,
  edge-support filter, and center-distance NMS. Per-dataset configs in
  `configs/*.json`.
- **Color pre-classification** (`color.py`): saturation-contrast bimetallic cue
  (checked first) + redness-vs-yellowness copper/gold split. Validated on both
  labeled datasets and the custom set.
- **Validation results** recorded in §6.
- **Web app**: FastAPI backend (`server.py`) + vanilla-JS canvas frontend
  (`app/static/`). Verified end-to-end (dataset listing, detection, label
  save/load, export → symlinked `images/` + YOLO `labels/`).
- **CLI**: `detect`, `test`, `export`.
- **Docs**: `dataset-app/README.md` + this plan.

**v1 is complete.** The v2 extensions (loading indicators, server cache +
auto-save + mark-done gating, and multi-image scene correspondence) are designed
in §11 and are **implemented** (§11.7 milestones verified):

- **Loading indicators** (`app/static/`): a spinner + per-stage status line over
  the canvas, cleared only for the current `loadSeq`.
- **Detection cache + auto-save** (`app/core/cache.py`): per-image detection
  results cached on disk keyed by config hash + image mtime (re-opening an image
  is instant); every edit auto-saves on a debounce; the `Save` button is now
  **"Mark done"** and gates export (`export_dataset(include_undone=False)`).
- **Scene grouping + correspondence** (`app/core/correspondence.py`): scenes are
  auto-suggested by timestamp gap and confirmed/merged/split in the UI; per-scene
  analysis matches coins across views via homography + appearance, adds missed
  coins (`projected`), flags spurious ones (`unmatched`), and propagates the
  reference image's denominations to every matched coin.
- **CLI**: `detect`, `test`, `export` (+ `--include-undone`), `scenes`, `analyze`.

Verified on `datasets/custom-coin-ds` (69 images → 5 scenes): scene analysis
reports ~88 matched / 77 added / 22 unmatched on scene 2, and `export` writes
only the `done` images to `datasets/custom-coin-ds/labels/`.

To start labeling: `cd dataset-app && uv run uvicorn app.server:app --reload`,
then open `http://127.0.0.1:8000/`.

---

## 11. Feature extensions (v2)

> **Decisions locked in with the user (v2):**
> - Auto-save cache: **server-side detection cache + browser auto-save**; the
>   `Save` button becomes **"mark done"** and gates export.
> - Scene grouping: **auto-suggest by timestamp gap + manual confirm** (merge/split).
> - Cross-view matching: **appearance + homography RANSAC**.
> - Reference workflow: **single reference image per scene**; denominations
>   propagate to matched coins; the user only verifies circles + id matches in
>   the other images.
> - Export: **only `done` images** are exported.

The v1 pipeline (§1–§10) is unchanged and remains the base. This milestone adds
three capabilities on top of it:

1. **Loading indicators** — visible progress while an image is fetched and
   detected (fixes the "image doesn't appear to load" / queued-preprocessing
   symptom).
2. **Server detection cache + browser auto-save** — detection results are cached
   on disk (so re-opening an image is instant), and every edit is auto-saved
   continuously. The `Save` button is repurposed to *"mark done"*; only done
   images are exported.
3. **Multi-image scene correspondence** — group the consecutive photos of one
   coin layout, run cross-view matching (appearance + homography RANSAC), label a
   single **reference** image, and propagate denominations *and* improved
   detections to the other images, where the user only verifies circles + ids.

### 11.1 Loading indicators

**Problem:** on 4000×3000 images the synchronous `/detections` call can take a
moment, and rapid navigation queues requests; the canvas shows nothing until the
response lands.

**Fix (frontend, `app/static/`):**
- Add a `#loading-overlay` (absolute-positioned over the canvas) with a CSS
  spinner and a status line.
- `setLoading(text)` shows it, `clearLoading()` hides it. In `loadImage`, show
  it before `fetchImage`/`fetchJSON` and clear it **only when `seq === loadSeq`**
  (reuse the existing race guard so a stale response never leaves a spinner up).
- Report per-stage labels: "Loading image…", "Running detection…",
  "Loading saved labels…" so the user can tell *what* is slow.
- Because detection is served from the cache (11.2), the detection stage is
  normally instant; the spinner mainly covers the first load of each image.

### 11.2 Server detection cache + browser auto-save

**Problem:** re-opening an image re-ran detection (slow), and edits required an
explicit Save click.

**Server detection cache (`app/core/cache.py`, dir `data/cache/`):**
- Cache the result of `/detections` per image as
  `data/cache/<stem>.json`, storing `{width, height, objects, config_hash,
  image_mtime}`.
- On request, return the cached entry if `config_hash` matches the current
  detection+color config **and** `image_mtime` matches the source file; otherwise
  recompute and write the cache. This makes repeated navigation instant and
  avoids the queued-preprocessing stall.
- Config hash = stable hash of the `DetectionConfig`/`ColorConfig` dicts (so
  retuning thresholds invalidates the cache).

**Browser auto-save (`app/static/app.js`):**
- `state.dirty` already tracks edits; add a debounced `autosave()` (≈500 ms) that
  POSTs the current `{done, objects}` to `/api/images/{stem}/labels`.
- Flush the pending save when navigating to another image or on `beforeunload`
  so no edit is lost.
- The working-label JSON schema gains a top-level `done` flag:
  ```json
  { "done": false, "objects": [{ "cx": …, "cy": …, "r": …, "group": …, "denom": …, "id": … }] }
  ```
- The **`Done`** button (was `Save`) POSTs `/api/images/{stem}/done` to set
  `done=true`. It is the only manual step; everything else auto-saves.
- `refreshFromServer` no longer needs to be called on every save; the list is
  refreshed when an image is marked done.

**Data-model additions (`app/core/labels.py`):**
- `Detection` gains `id: int | None = None` (the scene coin-instance id); included
  in `to_dict`/`from_dict`.
- `read_working_state(path) -> (list[Detection], done)` and
  `write_working_state(path, detections, done)`; `read_working_labels` is kept as
  a thin compatibility wrapper (objects only).
- `export_dataset(..., include_undone=False)` — by default only exports images
  whose working state has `done=true`; `--include-undone` forces all.

### 11.3 Multi-image scene correspondence — `app/core/correspondence.py`

**Concept.** The consecutive photos of one layout are a set of views of the same
planar scene (coins on a table). Because the scene is (approximately) planar, a
single **homography** maps the table between any two views. We use that to match
each coin across views and to propagate labels, and we use **appearance** to
verify each match.

**Scene grouping (`suggest_scenes`):** split the sorted image list into scenes
where the gap between consecutive timestamps exceeds a threshold (e.g. >15 s —
the custom data shows in-scene gaps of 1–5 s and re-arrangement gaps of 14–41 s).
The grouping is stored in `data/scenes.json`; the user can confirm/merge/split.

**Per-scene analysis (`analyze_scene(stems, reference_stem, detection_cfg,
color_cfg)`):**
1. **Detect + classify** each image with the existing `detect_coins` +
   `classify_group` (results served from / stored in the detection cache).
2. **Reference** is the image the user will label (default: the scene's first
   image, or the one with the most detected coins). Each reference coin gets an
   integer **id** (0..n-1).
3. **Homography to reference** for every other image:
   - Downscale the two images (e.g. to ~1200 px) for speed, detect SIFT/ORB
     keypoints + descriptors on the grayscale, match (BFMatcher + Lowe ratio
     test), and fit a homography with `cv2.findHomography` (RANSAC). This maps
     reference pixel coords → target pixel coords.
4. **Match coins:** project each reference coin center into the target view via
   `H`; find the nearest detected circle within a tolerance (a fraction of the
   coin radius). This yields candidate correspondences.
5. **Verify with appearance:** warp the reference coin crop into the target frame
   with `H`, and compare it to the matched target crop (normalized cross-correlation
   or MSE over a masked disk). Accept the correspondence only if similarity passes
   a threshold; otherwise flag it for manual review (wrong id / different coin).
6. **Improve detection:**
   - *Add missed coins*: a reference coin that projects into a target view but has
     no detected circle there is added as a synthetic detection at the projected
     center/radius (flagged `source="projected"`). The reference confirms it is a
     real coin, so this is a safe correction.
   - *Flag spurious coins*: a detected coin in a non-reference view that matches
     no projected reference coin (and no reference coin is nearby) is a likely
     false positive → marked `source="unmatched"` for the user to confirm/delete.
7. **Result** (`SceneMatch`): per-stem `list[Detection]` with `id` set, plus a
   summary of matched/added/unmatched counts and per-image homography quality
   (inlier ratio) so the user can trust (or re-run) the match.

**Denomination propagation (`propagate_denoms`):** when the user assigns a
denomination to reference coin `id=i`, set `denom` (and `group`) on **every**
detection in the scene with `id==i`. The other images therefore inherit
denominations with zero extra labeling; the user only verifies circles + ids.
Propagation is **non-destructive**: it reads each image's *current* working
labels (the circles the user has already verified/corrected) and only fills in
the denomination/group of coins whose `id` matches a reference denomination.
Moved, added, or deleted circles are left exactly as the user placed them —
propagation never resets manual edits.

**Caching:** per-scene analysis results are cached under `data/cache/scenes/<id>.json`
(keyed by image mtimes + config hash), so re-opening a scene is instant.

**Note on speed:** full-resolution SIFT on 4000×3000 is expensive; features are
computed on downscaled copies and detection stays at full resolution. The
homography and projections are exact under downscaling (scale cancels).

### 11.4 Data model summary (v2)

- `Detection`: `cx, cy, r, confidence, group, denom, id` (`id` = scene coin
  instance, `None` if not matched).
- Working label JSON: `{ "done": bool, "objects": [Detection...] }`.
- `data/scenes.json`: `{ "scenes": [ { "id": 0, "stems": [...] }, ... ] }` plus
  a `reference` per scene.
- Scene analysis cache: `data/cache/scenes/<id>.json`.

### 11.5 API additions (v2)

- `GET  /api/scenes` → `{ suggested: [...], confirmed: [...] }`.
- `POST /api/scenes` → persist confirmed grouping (and per-scene reference).
- `POST /api/scenes/{id}/analyze` → **start** a background analysis job; returns
  `{ job_id, scene_id, total }` immediately. The job detects + corresponds every
  image, writes the baseline per-stem objects (with ids) to the working labels,
  and caches the result. Accepts an optional body `{ "rough": { stem: [{cx, cy,
  r}, ...] } }`; for covered stems the rough set **replaces** the detector's
  circles and each one is refined to the nearest detection.
- `GET  /api/scenes/{id}/result` → the cached analysis result for a scene
  (including `homographies`, per-coin `ellipse`, `coin_support` and
  `low_support`), so the frontend can restore it after a reload.
- `GET  /api/jobs/{job_id}` → poll a running analysis job:
  `{ status, done, total, current_stem, stats, result, error }` so the UI can
  show live progress ("analyzed 5/12 images").
- `POST /api/scenes/{id}/propagate` → copy reference denominations onto the
  scene's matched coins. Operates on each image's **current** working labels and
  only updates coins whose `id` matches a reference denomination, so manual
  edits (moved/added/deleted circles) are preserved.
- `POST /api/images/{stem}/done` → mark an image done.
- `POST /api/images/{stem}/labels` → now accepts `{done, objects}` (auto-save).
- `/api/images/{stem}/detections` → served from the on-disk detection cache.

### 11.6 Frontend workflow (v2)

1. **Scene list** (new panel): shows suggested scenes with image counts; the user
   confirms, merges/splits, and picks the **reference** image for each. Selecting
   a scene highlights its images in the image list (blue tint + `S<id>` badge),
   and an **"Add to scene" / "Remove from scene"** toggle lets the user move the
   current image into/out of the selected scene.
2. **Analyze scene** button → starts a background analysis job; the panel shows a
   live progress bar ("Analyzing scene X: 5/12 images (…stem…)"), and the browser
   console logs when analysis starts and finishes (duration + matched/added/
   unmatched counts).
3. **Reference labeling:** open the reference image, assign denominations via the
   palette; each coin shows its id. Auto-save persists it.
4. **Verify other images:** step through each scene image; circles already carry
   the inherited denomination + id. The user checks circles and that ids are
   correct; if a match is wrong they re-assign the id (or mark it unmatched /
   re-detect). Auto-save persists corrections. Unclassified circles (no group
   yet) are drawn **dashed and bright** so they stand out for review.
5. **Propagate** → copies the reference's denominations onto the matched coins of
   the other images *without* touching the user's manual circle edits.
6. **Mark done** per image (or per scene) when verified; export only includes done
   images.

### 11.7 Milestones (v2)

1. **Cache + auto-save** — `cache.py`, `done` flag in working labels, debounced
   auto-save in `app.js`, `/done` endpoint, `export_dataset(include_undone=False)`.
   Verify reload is instant and no edit is lost.
2. **Loading overlay** — spinner + per-stage text in `app.js`/`index.html`/`style.css`.
3. **Scene grouping** — `suggest_scenes`, `data/scenes.json`, `/api/scenes`
   (GET/POST), scene panel UI (merge/split, pick reference).
4. **Correspondence** — `correspondence.py` (homography + appearance matching,
   detection improvement), `/api/scenes/{id}/analyze`, scene result cache.
5. **Propagation + verification UI** — `/api/scenes/{id}/propagate`, id display,
   verify/re-assign workflow in the canvas.
6. **End-to-end validation** — run grouping + correspondence on the custom data,
   check match quality, and confirm a scene exports correctly (only done images).

### 11.8 Risks & open items (v2)

- **Planarity:** the table is only approximately planar; coin thickness causes
  slight parallax. Homography RANSAC tolerates it, but very oblique views may
  need a per-coin refinement or the fundamental matrix. Keep the reference view
  as the most frontal one.
- **Appearance similarity:** 1c vs 2c (and some golds) look alike; appearance
  verification can confuse them. The user's verification step is the safety net.
- **Featureless images:** a blurry or low-texture view may yield too few
  keypoints for a stable homography → flag low-inlier scenes and let the user
  re-run or skip.
- **Elliptical coins:** Hough finds circles, but oblique coins are ellipses; the
  projected-center matching still works, but the radius is approximate.
- **Cache invalidation:** any change to detection/color config or to the source
  image must invalidate the cache (config hash + image mtime).
- **Large scene state:** auto-save writes on every edit; debounce must avoid
  spamming the server and must flush on navigation/unload.

### 11.9 Follow-up refinements (v2.1)

**Scene membership in the image list.** Selecting a scene now highlights its
images in the image list (blue tint + `S<id>` badge) so the user sees at a glance
which shots belong to the selected scene. A **"Add to scene" / "Remove from
scene"** toggle in the scene panel moves the currently-open image into or out of
the selected scene; removing the reference reassigns the reference to the first
remaining stem, and a scene cannot be shrunk below one image.

**Console logging.** `[analyze]` and `[propagate]` now log to the browser console
when they start and when they finish, including the duration (seconds) and quick
stats (matched / added / unmatched for analyze; denomination count and total
labeled coins for propagate). This gives a quick, at-a-glance record of what the
tool did without relying on the status line.

**Background analysis + job queue.** Because `analyze_scene` is slow (100–200 s
for a large scene), `POST /api/scenes/{id}/analyze` no longer blocks the request:
it spawns a **daemon thread**, returns `{ job_id, scene_id, total }` immediately,
and the frontend polls `GET /api/jobs/{job_id}` every ~500 ms. The scene panel
shows a live progress bar ("Analyzing scene X: 5/12 images (…stem…)"). The
registry is in-memory (module-level dict + lock) and per-server-process; jobs are
not persisted across restarts.

**Grey-circle visibility.** Unclassified circles (`group === null`, i.e. not yet
assigned a denomination/group) are now drawn **dashed** with a **brighter
light-grey** and a slightly thicker stroke, so they clearly stand out from the
classified (solid, colored) circles and are easy to spot for review.

**Non-destructive propagate fix.** Previously `propagate` rebuilt every scene
image from the cached analysis result, which **reset** any manual edits the user
had made (moved/added/deleted circles) — exactly what the user hit after labeling
the reference, marking it done, editing other images, then pressing Propagate.
The new `propagate_denoms` operates on each image's **current working labels**:
it reads the circles the user has already verified/corrected and only fills in
`denom`/`group` for coins whose `id` matches a reference denomination. Positions,
radii, and manual additions/deletions are preserved. Propagation no longer
requires the scene to have been analyzed first (if no coin carries an `id` that
matches a reference denomination, it is a no-op).

### 11.10 Correspondence refinements (v2.2)

Three capability gaps the user identified were closed in `correspondence.py`.

**1. Homography + projective distortion are now captured and persisted.**
Previously the reference→view homography `H` was fitted, used for matching, then
discarded. Now `analyze_scene` stores `H` (9 floats), `ref_scale` and `tgt_scale`
per stem in `SceneResult.homographies` (identity for the reference). For every
matched / projected coin it also stores a **projected ellipse**
(`{cx, cy, a, b, angle}`, from sampling the reference circle and fitting an
ellipse through `cv2.fitEllipse`) in `CoinView.ellipse`. A coin on a tilted table
is an ellipse under perspective, so this captures the exact shape to cut out for a
synthetic dataset. Exposed via `--dump-geometry` on the CLI (writes homographies +
per-coin ellipses + support) and `GET /api/scenes/{id}/result` for the frontend.
`SceneResult.to_dict/from_dict` round-trips the new fields.

**2. Cross-view support / low-support flagging.** Each reference coin now carries
a `coin_support` count (number of views it was verified in, including the
reference). Coins matched in fewer than `MIN_CONSISTENT_VIEWS` (2) views are
listed in `low_support` and drawn with a **red dashed ring** in the UI so the
user can review them. Note: low support is a *warning*, not proof the coin is
wrong — a real coin that is occluded/missed in the other views also has support 1.
So the tool flags rather than auto-deletes (consistent with the verify-first
workflow). The reference-hub model was kept (one reference, every other view maps
to it).

**3. Rough-annotation refinement.** `analyze_scene` now accepts `rough_labels`
(`{stem: [{cx, cy, r}, ...]}`). For a covered stem, `_refine_with_rough`
**replaces** the detector's circles with the rough set: each rough circle snaps to
the nearest detected circle within `REFINE_SNAP_TOL` of its radius (adopting the
detection's accurate geometry), and a rough circle with no nearby detection is
kept as-is so the user can add coins the detector missed. This lets the user give
approximate coin positions and have analysis refine them, instead of re-running
detection from scratch. Wired through `POST /api/scenes/{id}/analyze` (`rough`
body), the CLI `--rough <json>`, and a frontend **Rough** mode (click to place
approximate positions, drag to set radius, "Clear rough" to reset).

### 11.11 Re-match, un-mark-done, and pixel-size fix (v2.3)

Three follow-up refinements on top of v2.2.

**1. Re-match without re-detection.** `rematch_scene` / `rematch_views` re-run
cross-view correspondence on a scene's **not-done** images **without detecting
coins**. Instead of matching image features (SIFT), it aligns the **known circle
positions**: an initial similarity (scale from the median radius ratio,
translation from the centroids — assuming no rotation), a greedy
nearest-neighbour match, then a RANSAC homography to capture the small
perspective difference between the photos. Each reference coin that carries an
`id` and a `denom` is then projected through `H` and snapped to the nearest
existing circle within `snap_tol_frac` of the projected radius. On a not-done
image the assigned id/denomination is **overwritten** from the reference,
correcting stale or wrong assignments from an earlier pass; circles with no
nearby reference coin are left as-is. This removes the appearance gate
(`APPEARANCE_MIN`) that was rejecting matches on views that differ more from the
reference (the "Re-match does nothing" case). Wired through
`POST /api/scenes/{id}/rematch` (background job, body `{snap_tol_frac}` optional),
the CLI `rematch <scene_id> [--reference ...] [--snap-tol-frac ...]`, and a
frontend **Re-match** button.

**2. Un-mark an image as done.** `POST /api/images/{stem}/done` now accepts a body
`{"done": false}` to clear the flag; `true` (or no body) marks it done. The
frontend "Mark done" button toggles (`toggleDone`) and its label/title reflect the
current state, so a mis-marked image can be reopened for editing without having to
edit JSON.

**3. Pixel-size coin fix.** A degenerate / low-inlier homography could collapse a
projected coin's radius to a fraction of a pixel (`max(1.0, ...)`), drawing a
tiny dot. `_projected_radius_safe` now floors the projected radius at
`MIN_PROJECTED_RADIUS_FRAC` (0.3) of the reference radius (scaled by relative
image size), so projected coins stay a reasonable apparent size even when the
homography is poor. The raw detector's own radius filters are unchanged — this only
guards the *projected* (cross-view) coins.
