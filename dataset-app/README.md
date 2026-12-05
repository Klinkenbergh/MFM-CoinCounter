# Dataset App — Coin Labeling Tool

A self-contained tool for turning **raw multi-coin photos** into a **labeled
YOLO dataset** that the `coin_cntr` training code can consume. It lives entirely
inside `dataset-app/` and is independent of the training package in `src/`.

It does three things:

1. **Detect** coins in a photo with classical circle detection
   (`cv2.HoughCircles`).
2. **Pre-classify** each detected coin by color into one of three coarse groups
   — **copper** (1/2/5c), **gold** (10/20/50c), **bimetallic** (1€/2€).
3. Provide a **web app** to review, correct, and classify the detections, then
   export them as a YOLO dataset.

---

## Setup

```bash
cd dataset-app
uv sync          # install dependencies into .venv
```

The only runtime deps are `numpy`, `pillow`, `opencv-python-headless`,
`fastapi`, and `uvicorn` (declared in `pyproject.toml`).

---

## The web app

```bash
cd dataset-app
uv run uvicorn app.server:app --reload
```

Open `http://127.0.0.1:8000/`. It works on `datasets/custom-coin-ds` by
default:

- **Raw photos:** `datasets/custom-coin-ds/raw-images/`
- **In-progress labels:** `dataset-app/data/labels/<stem>.json`
- **Exported dataset:** written back to `datasets/custom-coin-ds/`

### Workflow

1. The image list (left) shows all raw photos and their label status
   (`done` / in-progress / unlabeled), with a progress bar of finished images.
2. Click an image to load it. A spinner shows the current stage ("Loading
   image…", "Loading saved labels…", "Running detection…"). If you've already
   saved labels they're loaded; otherwise the tool runs circle detection + color
   pre-classification (served from an on-disk cache, so re-opening is instant).
3. Coins are drawn as circles, colored by group:
   - orange = copper, yellow = gold, blue = bimetallic, grey = unclassified.
   Each circle shows its scene coin **id** (`#0`, `#1`, …) when one is set.
4. **Click a coin** to select it, then pick a denomination from the bottom bar
   (`1c … 2€`). Buttons in the selected coin's group are highlighted as
   suggestions.
5. **Adjust geometry** by dragging the coin (move) or the handle at its
   upper-left (resize). Pan with the right/middle mouse button or on empty
   space; zoom with the scroll wheel.
6. **Add a missing coin** with the `Add coin` button (or press `A`), then click
   and drag to size it. **Delete** the selected coin with `Del`.
7. **Auto-save** — every edit (move/resize/add/delete/denom) is saved on a short
   debounce, so there's no manual Save step.
8. **`Mark done`** (or `Ctrl+S`) flags the current image as finished; done images
   count toward the progress bar and are the only ones exported. Click it again
   to un-mark.

> **Orientation:** phone photos sometimes carry an EXIF rotation tag. The app
> bakes that orientation into both the served image and the detection space
> (and the export sizes), so coins always line up with the photo as shown —
> no 90° mismatch.

### Scenes (multi-image correspondence)

The custom photos are consecutive shots of the same coin layout, so the app
groups them into **scenes** (by timestamp gap, configurable — default 15 s) and
runs cross-view correspondence so you only label one image per scene:

1. The **Scenes** panel (bottom-left) lists the suggested grouping. You can
   merge/split scenes and pick the **reference** image for each. Selecting a
   scene highlights its images in the image list (blue tint + `S<id>` badge), and
   an **Add to scene / Remove from scene** toggle moves the current image
   into/out of the selected scene.
2. **Analyze** runs detection + correspondence for the selected scene on a
   background job: a progress bar in the panel shows "Analyzing scene X: 5/12
   images (…stem…)" while it runs, and the browser console logs when it starts
   and finishes (duration + matched/added/unmatched counts). Every image's coins
   are matched across views (homography + appearance), missed coins are added
   (source `projected`), and spurious detections are flagged (source
   `unmatched`). The result is cached on disk and includes the reference→view
   **homography** and each coin's **projected ellipse** (the perspective shape),
   so coins can later be cut out accurately. Coins matched in only one view are
   flagged with a **red dashed ring** (`low_support`) for review. Images you've
   already marked **done are never overwritten** — their labels are left exactly
   as you saved them.
3. Label the **reference** image's coins (each shows its id). **Propagate** then
   copies those denominations to every coin with the same id in the other images
   of the scene. Propagate is **non-destructive**: it works on the circles you've
   already verified/corrected and only fills in the denomination — moved, added,
   or deleted circles are left exactly as you placed them. Images marked **done**
   are skipped, so a finished image's labels never change.
4. Step through the other images to **verify** circles and ids; correct any wrong
   id by re-assigning, or delete spurious coins. Unclassified circles (no group
   yet) are drawn **dashed and bright** so they stand out for review. Auto-save
   persists everything.
5. If detection struggles on a view, use **Rough** mode: toggle it, click to drop
   approximate coin positions (drag to set radius, **Clear rough** to reset), then
   **Analyze** again — the rough set replaces that image's detected circles and
   each one snaps to the nearest accurate detection.
6. If you've already verified some images but want to re-run correspondence on the
   rest (e.g. after correcting a circle position) without re-running detection, use
   **Re-match** — it re-fits the reference→image transform and re-assigns
   ids/denominations onto the scene's **not-done** images only, snapping each
   circle to the nearest projected reference coin (within the matching
   tolerance). Done images and the reference are left untouched.
7. **Mark done** each verified image; export only includes done images.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `←` / `→` | Previous / next image |
| `A` | Toggle add-coin mode |
| `Del` / `Backspace` | Delete selected coin |
| `Ctrl+S` | Mark the current image done |
| `Esc` | Deselect coin / exit add mode |

### Exporting

`Export dataset` writes the working labels to `datasets/custom-coin-ds/` as a
YOLO dataset: `images/` (symlinked to `raw-images/` by default) plus `labels/`
with one `<stem>.txt` per image, each line `class cx cy w h` (normalized).
**Only images marked done are exported** (pass `--include-undone` to the CLI or
`{include_undone: true}` to the API to force all). Coins you haven't classified
yet are dropped. Use `--copy` (see CLI) to copy images instead of symlinking.

---

## The CLI

```bash
uv run python -m app.cli <command> ...
```

### `detect` — one image

```bash
uv run python -m app.cli detect <image> [--out annotated.jpg] [--config cfg.json]
```

Prints the detected circles (`cx cy r confidence group`) and optionally writes
an annotated image.

### `test` — evaluate against a labeled dataset

```bash
uv run python -m app.cli test <dataset> [--obb] [--split train|val|test] \
    [--limit N] [--iou 0.5] [--json out.json] [--config cfg.json]
```

Reports detection precision/recall, mean center error, and the 3-way group
confusion matrix. Used to tune the defaults.

### `export` — assemble the final dataset

```bash
uv run python -m app.cli export \
    [--source datasets/custom-coin-ds/raw-images] \
    [--labels dataset-app/data/labels] \
    [--out datasets/custom-coin-ds] \
    [--copy] [--include-undone]
```

By default only images marked **done** are exported; `--include-undone` forces
every labeled image.

### `scenes` — list the auto-suggested scene grouping

```bash
uv run python -m app.cli scenes [--raw datasets/custom-coin-ds/raw-images] [--gap 15.0]
```

### `analyze` — run cross-view correspondence on one scene

```bash
uv run python -m app.cli analyze <scene-index> \
    [--raw datasets/custom-coin-ds/raw-images] [--gap 15.0] \
    [--reference <stem>] [--config cfg.json] \
    [--rough rough.json] [--dump-geometry geometry.json]
```

Reports per-image matched/added/unmatched counts, flags scenes whose homography
had few inliers, and lists low-support coins (matched in only one view).
`--rough` refines detection from a JSON file of approximate positions
(`{ "stem": [{cx, cy, r}, ...] }`); `--dump-geometry` writes the reference→view
homographies, each coin's projected ellipse, and cross-view support to a JSON
file for later accurate coin cutting.

### `rematch` — re-run matching on a scene's not-done images

```bash
uv run python -m app.cli rematch <scene-index> \
    [--raw datasets/custom-coin-ds/raw-images] [--labels dataset-app/data/labels] \
    [--gap 15.0] [--reference <stem>] [--config cfg.json] [--snap-tol-frac 0.45]
```

Re-runs cross-view correspondence **without re-detecting coins**. Instead of
matching image features (SIFT), it uses the **known circle positions** to align
each not-done image to the reference: an initial similarity (scale from the
median radius ratio, translation from the centroids — assuming no rotation), a
greedy nearest-neighbour match, then a RANSAC homography to capture the small
perspective difference. Each reference coin is then projected and snapped to the
nearest existing circle within `--snap-tol-frac` (default: the matching
tolerance) of the projected radius. Done images and the reference are skipped.
On a not-done image the assigned id/denomination is **overwritten** from the
reference, correcting stale or wrong assignments from an earlier pass.

---

## Color pre-classification

The classifier (`app/core/color.py`) uses **relative, lighting-robust**
features over the interior disk of each coin:

- **Copper vs. gold** — `redness - yellowness = mean(R-G) - mean(G-B)`. Copper
  is redder (positive), gold yellower (negative).
- **Bimetallic** — detected first via **radial saturation contrast**
  `|sat(center) - sat(ring)|` (a bimetallic coin's silver region differs
  strongly in saturation from its gold ring), with a low-saturation-pixel
  fraction as fallback. This works even when the silver is warm/dark/oxidised.

Decision order: **bimetallic** (if contrast/saturation threshold met) → then
**copper** (if `redness - yellowness >= margin`) → else **gold**. Bimetallic is
checked first because a bimetallic coin's gold ring can be copper-toned and
would otherwise trip the copper rule.

---

## Configuration

Detection and color parameters are **domain-specific** (busy vs. smooth
backgrounds, dull vs. bright coins), so they live in per-dataset JSON files in
`dataset-app/configs/`:

| File | Dataset | Detection P / R | Group accuracy |
|------|---------|-----------------|----------------|
| `custom.json` | `datasets/custom-coin-ds` (visual check) | 8/8 coins | 8/8 groups |
| `euro-coins.json` | `datasets/euro-coins-dataset` | 0.839 / 0.958 | 0.885 |
| `obb.json` | `datasets/euro-coin-detection-tfngl` (OBB test) | 0.942 / 0.946 | 0.753 |

Each file has a `detection` and a `color` section that overrides the dataclass
defaults in `app/core/detection.py` / `app/core/color.py`. The web app loads
`custom.json`; the CLI loads whatever you pass with `--config`.

---

## Package layout

```
dataset-app/
├── pyproject.toml          # standalone deps
├── configs/                # per-dataset detection + color JSON
├── app/
│   ├── cli.py              # detect / test / export / scenes / analyze
│   ├── server.py           # FastAPI backend
│   ├── static/             # vanilla-JS canvas frontend
│   └── core/
│       ├── detection.py    # HoughCircles + edge-support/NMS filters
│       ├── color.py        # group classifier
│       ├── labels.py       # Detection/GT model, YOLO + working-label IO, export
│       ├── evaluate.py     # detection + classification metrics
│       ├── correspondence.py  # (v2) scene grouping + cross-view matching
│       ├── cache.py        # (v2) on-disk detection / scene result cache
│       └── visualize.py    # annotated-image output
└── data/                   # git-ignored working state
    ├── labels/<stem>.json  # working labels (done flag + objects)
    ├── cache/              # detection + scene result cache
    └── scenes.json         # confirmed scene grouping
```

> The web app and CLI use `dataset-app/data/` for in-progress state (working
> labels, detection/scene cache, scene grouping); `export` converts those into
> the final YOLO dataset.
