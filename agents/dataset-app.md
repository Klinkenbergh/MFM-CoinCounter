# Dataset App — coin labeling tool

The **`dataset-app/`** directory is a self-contained **labeling tool** that turns
raw multi-coin photos into a **labeled YOLO dataset** that the `coin_cntr`
training code can consume. It lives entirely in its own folder, has its **own
`pyproject.toml` / `uv` project**, and does **not** touch the training package in
`src/coin_cntr/` (it only writes datasets that the training code later reads).

> This file documents **what is implemented**. The original `PLAN.md` was removed
> once the tool was built and validated. The user-facing run instructions live in
> `dataset-app/README.md`; this file is the agent-oriented summary.

## What it does

1. **Detect** coins in a photo with classical circle detection
   (`cv2.HoughCircles` + background rejection, edge-support filter, NMS).
2. **Pre-classify** each detected coin by color into one of three coarse groups —
   **copper** (1/2/5c), **gold** (10/20/50c), **bimetallic** (1€/2€) — using
   lighting-robust relative features (redness-vs-yellowness for copper/gold,
   radial saturation contrast for bimetallic).
3. Provide a **web app** to review, correct, and classify the detections, then
   **export** them as a YOLO dataset.

The tool groups the consecutive photos of one coin layout into **scenes**, runs
**cross-view correspondence** (homography + appearance matching) so you only have
to label one **reference** image per scene, and **propagates** denominations to
the matched coins in the other images. It also adds missed coins and flags
spurious ones.

## How it relates to training

- It produces `datasets/custom-coin-ds/` (`images/` + `labels/`, plain YOLO
  `class cx cy w h`, normalized). That directory is then fed into the **unified
  dataset pipeline** as an extra dataset root (see `datasets.md`), e.g.:

  ```bash
  uv run coin_cntr dino-single train \
    --dataset datasets/euro-coins-dataset,datasets/custom-coin-ds
  ```

- The denominations use the **canonical** ordering (`0=1c … 7=200c`), so labels
  are directly comparable with the other datasets (see `datasets.md`).

## Run it

```bash
cd dataset-app
uv sync                          # install deps into .venv (numpy, pillow, opencv, fastapi, uvicorn)
uv run uvicorn app.server:app --reload   # web app at http://127.0.0.1:8000/
```

The web app works on `datasets/custom-coin-ds` by default:
- Raw photos: `datasets/custom-coin-ds/raw-images/`
- In-progress labels: `dataset-app/data/labels/<stem>.json` (auto-saved, git-ignored)
- Exported dataset: written back to `datasets/custom-coin-ds/`

There is also a CLI (`uv run python -m app.cli <cmd>`) with `detect`, `test`
(evaluate detection/color against a labeled dataset), `export`, `scenes`,
`analyze` (run correspondence on a scene), and `rematch` (re-run matching on a
scene's not-done images without re-detecting). See `dataset-app/README.md` for
the full CLI reference and keyboard shortcuts.

## Detection / color defaults

Detection and color parameters are **domain-specific** (busy vs. smooth
backgrounds), so per-dataset JSON files live in `dataset-app/configs/`:
`custom.json`, `euro-coins.json`, `obb.json`. The web app loads `custom.json`;
the CLI takes `--config`. Recorded validation results:

| File | Dataset | Detection P / R | Group accuracy |
|------|---------|-----------------|----------------|
| `custom.json` | `datasets/custom-coin-ds` (visual check) | 8/8 coins | 8/8 groups |
| `euro-coins.json` | `datasets/euro-coins-dataset` | 0.839 / 0.958 | 0.885 |
| `obb.json` | `datasets/euro-coin-detection-tfngl` (OBB test) | 0.942 / 0.946 | 0.753 |

## Package layout

```
dataset-app/
├── pyproject.toml          # standalone deps (own uv project)
├── configs/                # per-dataset detection + color JSON
├── app/
│   ├── cli.py              # detect / test / export / scenes / analyze / rematch
│   ├── server.py           # FastAPI backend
│   ├── static/             # vanilla-JS canvas frontend
│   └── core/
│       ├── detection.py    # HoughCircles + edge-support/NMS filters
│       ├── color.py        # group classifier
│       ├── labels.py       # Detection/GT model, YOLO + working-label IO, export
│       ├── evaluate.py     # detection + classification metrics
│       ├── correspondence.py  # scene grouping + cross-view matching
│       ├── cache.py        # on-disk detection / scene result cache
│       └── visualize.py    # annotated-image output
└── data/                   # git-ignored working state
    ├── labels/<stem>.json  # working labels (done flag + objects)
    ├── cache/              # detection + scene result cache
    └── scenes.json         # confirmed scene grouping
```

Key points for agents:
- `app/core/` is dependency-light and reusable without the web server.
- In-progress state lives in `dataset-app/data/` (git-ignored); `export` converts
  that into the final YOLO dataset.
- **Only images marked `done` are exported** by default (`--include-undone` to
  force all). This is the gating that keeps partially-labeled images out of the
  training set.
- **A `done` image is final.** The automated tools — scene *analyze*, *propagate*,
  and *rematch* (both the web endpoints in `app/server.py` and the CLI) — write
  labels through `app.core.labels.write_working_state_if_not_done`, which refuses
  to overwrite any image whose working state is already `done` (its `done` flag
  is preserved for images that are written). Only the human save / mark-done
  endpoints (`POST /api/images/{stem}/labels`, `POST /api/images/{stem}/done`)
  may write a `done` image, so agents should route any new automated label writes
  through `write_working_state_if_not_done` rather than `write_working_state`.
