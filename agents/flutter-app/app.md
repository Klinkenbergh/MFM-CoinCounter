# Flutter app — implemented on-device classifier

The **`flutter-app/`** directory is a self-contained Android app that runs the
**`dino-single`** classifier on-device and reports the predicted denomination
plus **accuracy and latency**. It is the "can this run on a phone?" test for the
training pipeline. It is independent of `src/coin_cntr/` (it only consumes the
exported ONNX models) and has its own Flutter project.

> Environment & sandbox setup live in `agents/flutter-app/ENVIRONMENT.md` and
> `agents/flutter-app/SANDBOX_SETUP.md`. This file describes **what the app is
> and how it works** (the old `PLAN.md` was removed once the milestones were
> implemented).

## What it does

Pick or photograph **one coin crop** → the app returns the denomination
(1c/2c/5c/10c/20c/50c/1€/2€), the per-class confidence, and the end-to-end
latency. It is **single-coin only** — there is no detection / multi-coin pass
(that would need the segmentation or a detection model).

## The models that ship

The app ships **two `dino-single` checkpoints**, each with its own **fixed**
input size and preprocessing mode (see `models/models.json`). You can switch
models in the UI. Both are DINOv3-S, trained through the **unified dataset
pipeline**; the primary is a dynamic-size run, and a static comparison:

| | `s-dynamic` (primary) | `s-static` (comparison) |
|---|---|---|
| id | `dino-single-s-dyn512-e10-r3` | `dino-single-s-s256-e5-r3` |
| Backbone | `dinov3-vits16` (ViT-S/16), ~21M params | `dinov3-vits16` (ViT-S/16), ~21M params |
| Head | `nn.Linear(384, 8)` | `nn.Linear(384, 8)` |
| Val acc (best) | **0.884** | **0.872** |
| Custom-coin-val acc | **0.947** | 0.737 |
| Input size (fixed) | **512** | **256** |
| Preprocessing | **aspect_pad** (aspect-preserving + edge-pad) | **aspect_pad** (aspect-preserving + edge-pad) |
| Checkpoint | `models/trained/dino-single-s-dyn512-e10-r3/best.pt` | `models/trained/dino-single-s-s256-e5-r3/best.pt` |
| Training | dynamic 160–512 / eval 512, synthetic 1:3, 10 epochs, lr 0.001 | static 256, synthetic 1:3, 5 epochs, lr 0.001 |
| Training set | `datasets/euro-coins-dataset` + `custom-coin-ds` + `euro-coin-detection-tfngl` | same unified dataset |

Both are **head-only** checkpoints (the frozen backbone is excluded), so the
export script rebuilds the backbone, loads the safetensors into it, then loads
the head. Classes are `["1","2","5","10","20","50","100","200"]` cents
(index 0..7).

Both models were trained through the **unified dataset pipeline**. The
real/synthetic example counts in the table come straight from each checkpoint's
`training_meta` (new checkpoints record the full run). `scripts/build_app_models.py`
reads the registry metadata only from `training_meta` — there is no longer any
fallback to re-deriving it from the config or rebuilding the dataset — so the app
shows them in the Model stats card without hard-coding them.

### Why a fixed size per model (no runtime size override)

The DINOv3 rotary position embedding (`timm/layers/pos_embed_sincos.py`) bakes
the grid size into the exported graph (`denom = [float(s) for s in feat_shape]`),
so a single ONNX is only correct at its trace size. Verified in the notebook:
`dynamic_axes` with `dynamo=True` and the corrected `dynamic_shapes` both fail
at non-trace sizes, while a **static export is exact at its own size**
(parity ~1e-5). So the app **fixates each model at one static size** rather than
letting the user override it at runtime.

Each model ships one `.onnx` at its eval size: `s-dynamic` → 512 (aspect_pad),
`s-static` → 256 (aspect_pad). Note `s-dynamic` at 512 is a larger input and may
be slow on-device (software-GPU emulator) — that is a documented trade-off, not
a bug.

## Runtime

**ONNX Runtime Mobile**, one `.onnx` per model, backend selected at runtime. Why
not LiteRT / ExecuTorch: the ONNX export already works and matches PyTorch to
~1e-6, and the graph uses only standard ops (`MatMul`, `Gemm`,
`LayerNormalization`, `Softmax`, `Erf`, `Conv`), all supported by ONNX Runtime
on Android. ONNX Runtime on Android is a single Maven dependency
(`onnxruntime-android`) with a documented `OrtSession` API — no custom C++/NDK
build.

Two execution providers are exposed (in order):

1. **CPU** — XNNPACK. Guaranteed baseline; works everywhere.
2. **GPU** — NNAPI delegate. Lets the system route to the Adreno GPU/DSP where
   supported; ViT op coverage is partial, so expect some CPU fallback.

(NPU / Hexagon QNN is out of scope. int8 is only worth it if static quantization
with calibration is added — dynamic int8 degrades a ViT.)

## Export pipeline

Two scripts, both local:

- **`scripts/export_onnx.py`** exports a **single** checkpoint to ONNX and checks
  parity (used for one-off exports and the variant table below). It always
  exports a **static** `[1,3,img_size,img_size]` input (the dynamic-size export
  was removed — it is not correct for these models, see above).
- **`scripts/build_app_models.py`** exports **every** model in `APP_MODELS` to a
  static ONNX at its own fixed size, writes the **`models/models.json`**
  registry (single source of truth for the app), and runs a parity check per
  model. This is the script to run when changing the shipped model set:

```bash
uv run python scripts/build_app_models.py
```

For both, the input is an **already-normalized** `[1,3,H,W]` float tensor —
ImageNet mean/std stays in the app. Weights are inlined into one `.onnx` (no
external `.data` sidecar). Extra packages needed (not in the core deps):
`onnx onnxscript onnxruntime onnxconverter-common`.

```bash
uv run python scripts/export_onnx.py                     # fp32, one model
uv run python scripts/export_onnx.py --quantize fp16     # halve the size
uv run python scripts/export_onnx.py --quantize int8     # small but degrades ViT
```

The **`model.onnx`** files the app bundles live under
`android/app/src/main/assets/models/<id>/model.onnx` and are **git-ignored**
(large binaries). The `models/models.json` registry is small and **checked in**
(`git add -f` if the app dir is git-ignored).

## App architecture

```
flutter-app/
  lib/
    main.dart           # UI: pick/photo a crop, pick model + backend, show result + metadata
    inference.dart      # ModelInfo + InferenceResult + CoinInference (thin MethodChannel wrapper)
  android/app/src/main/kotlin/com/coincntr/coin_cntr/MainActivity.kt
                        # native ONNX Runtime wrapper + MethodChannel handler
  android/app/src/main/assets/models/<id>/model.onnx   # bundled models (git-ignored)
  android/app/src/main/assets/models/models.json       # model registry (checked in)
  assets/test/          # bundled crops + manifest for the integration test
```

- **Flutter (Dart)** handles the UI, image selection / photo capture (via
  `image_picker`), the model + backend selectors, and calls the native module.
  It does **not** preprocess the image — it passes raw image bytes to native.
- **Native Kotlin** (`MainActivity.kt`) loads `models/models.json`, lets the app
  pick a model, creates an `OrtSession` with the selected execution provider
  (CPU/XNNPACK or GPU/NNAPI), and runs inference. It also does the per-model
  preprocessing (squash or aspect_pad + ImageNet normalize) and EXIF
  orientation, returning `(classIndex, logits, inferMs, preprocessMs, totalMs)`.
- **MethodChannel** (`coin_infer`) exposes:
  - `availableBackends()` → `["cpu", "gpu"]`
  - `availableModels()` → the bundled models' metadata (id, name, backbone,
    valAcc, preprocess, inputSize, training map) from `models.json`
  - `init({backend, model})` → build/load the selected model's session with a
    backend (returns the active backend, since `"gpu"` may fall back to CPU when
    NNAPI is unavailable, plus the model's `inputSize`/`preprocess`)
  - `infer(bytes)` → `{index, logits, inferMs, preprocessMs, totalMs}`
  - `dispose()` → release the session

A small Kotlin module is needed because ONNX Runtime's execution providers
(XNNPACK/NNAPI) are configured in native code; Flutter has no first-class plugin
for selecting delegates.

### Per-model preprocessing

Each model declares its preprocessing mode in `models.json`, and the native
module picks the matching path. Every shipped model uses **`aspect_pad`**:

- **`aspect_pad`** — scale so the longer side = `size`, center, then edge-pad
  the shorter side by **replicating border pixels** (matches
  `resize_pad_to_tensor` in `src/coin_cntr/data/transforms.py`; no constant/grey
  bars). The **`squash`** path (square bilinear resize, which distorted the
  aspect ratio) is no longer used by any shipped model, but is kept in the
  native module for backwards compatibility.

Both paths apply the ImageNet mean/std normalization and feed a
`[1,3,size,size]` float tensor.

## Build, run and test

```bash
cd flutter-app
flutter pub get
flutter build apk --debug        # then: adb install build/app/outputs/flutter-apk/app-debug.apk
```

- **Unit tests:** `flutter test` (`test/inference_test.dart` — class-label
  mapping, result parsing, `ModelInfo.fromMap`; `test/widget_test.dart`).
- **On-device integration:** `flutter test integration_test/inference_test.dart -d <device>`
  — runs the real native ONNX Runtime module on a set of bundled single-coin
  crops and checks that the on-device prediction matches the Python ONNX
  reference for **each shipped model** (`assets/test/manifest.json` has a
  `reference_primary` field for the dynamic primary model and a
  `reference_static` field for the static comparison model).

Key build facts:

- `applicationId`/namespace `com.coincntr.coin_cntr`, `minSdk 24` (required by
  ONNX Runtime), JDK 17.
- Deps: `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`,
  `androidx.exifinterface:exifinterface:1.4.1`, plus `image_picker` and
  `material_ui` in Dart.
- **Impeller is disabled** in the manifest
  (`io.flutter.embedding.android.EnableImpeller=false`) because its OpenGLES
  backend doesn't draw on the emulator's software GPU. This does not affect
  measured inference latency (timed in native code).

## Status / results

- **M1 — Export:** done. Static per-model ONNX produced and parity-verified
  against PyTorch (each model at its own eval size, `aspect_pad`; ~1e-5
  max|Δ|).
- **M2 — CPU baseline:** done. App builds & runs; native module + Dart channel
  work; the bundled crops match the Python ONNX reference on the emulator; the
  UI end-to-end photo-pick → classify works. Recorded on the emulator (software
  GPU): ~210 ms inference / ~225 ms total (fixed-size, 160).
- **M3 — GPU (NNAPI):** implemented in code (the `"gpu"` backend adds the NNAPI
  delegate and the UI exposes a CPU/GPU selector), but the CPU-vs-GPU latency /
  accuracy delta still needs measuring on the **physical Samsung S25** (the
  emulator has no NPU and only a software GPU).
- **Multi-model + per-model preprocessing:** done. The app ships the dynamic
  primary (`s-dynamic`) and a static comparison (`s-static`), switches models in
  the UI, and applies each model's fixed size + preprocessing from `models.json`.
  Runtime size override was **dropped** (the dynamic-size ONNX export is not
  correct for these DINOv3 models — see above).
- **UI polish:** done. The Model / Backend / Model stats sections are
  collapsible, the content scrolls clear of the Android system navigation bar
  (`SafeArea`), and inference runs on a background thread so the results box
  shows a loading indicator instead of freezing. The Model stats card also
  shows the real/synthetic training-example counts and the training set from
  `models.json`.
- **M4 — dropped:** NPU (Hexagon/QNN) out of scope; int8 only if static
  quantization with calibration is added.

> The app is a **functional test**, not a product. The ViT-S/16 at 160×160 runs
> in well under ~50 ms on the Snapdragon 8 Elite via CPU XNNPACK (the emulator
> measured ~110 ms); the same ViT-S/16 at 512 is a larger input and noticeably
> slower on-device (emulator measured ~540 ms) — GPU is a "nice to have", not
> required, for a coin classifier.

## Key files

| File | Purpose |
|------|---------|
| `flutter-app/lib/main.dart` | UI + model/backend selectors + inference flow. |
| `flutter-app/lib/inference.dart` | `ModelInfo`, `InferenceResult` + `CoinInference` channel wrapper. |
| `flutter-app/android/app/src/main/kotlin/com/coincntr/coin_cntr/MainActivity.kt` | Native ONNX Runtime session + per-model preprocessing + MethodChannel. |
| `flutter-app/android/app/src/main/assets/models/models.json` | Model registry (id, name, backbone, valAcc, preprocess, input_size, training). |
| `flutter-app/android/app/src/main/assets/models/<id>/model.onnx` | Bundled models (git-ignored; regenerate with `scripts/build_app_models.py`). |
| `flutter-app/integration_test/inference_test.dart` | On-device parity test vs the Python ONNX reference per model. |
| `scripts/export_onnx.py` | Exports one PyTorch model to ONNX and checks parity. |
| `scripts/build_app_models.py` | Exports every shipped model + writes the `models.json` registry. |
