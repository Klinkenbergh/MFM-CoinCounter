# Flutter app — implemented on-device classifier

The **`flutter-app/`** directory is a self-contained Android app that runs the
**`dino-single`** classifier on-device and reports the predicted denomination
plus **accuracy and latency**. It is the "can this run on a phone?" test for the
training pipeline. It is independent of `src/coin_cntr/` (it only consumes the
exported ONNX model) and has its own Flutter project.

> Environment & sandbox setup live in `agents/flutter-app/ENVIRONMENT.md` and
> `agents/flutter-app/SANDBOX_SETUP.md`. This file describes **what the app is
> and how it works** (the old `PLAN.md` was removed once the milestones were
> implemented).

## What it does

Pick or photograph **one coin crop** → the app returns the denomination
(1c/2c/5c/10c/20c/50c/1€/2€), the per-class confidence, and the end-to-end
latency. It is **single-coin only** — there is no detection / multi-coin pass
(that would need the segmentation or a detection model).

## The model that ships

`dino-single` on the **ViT-S/16** backbone (smallest, and best val acc of the
three sizes).

| | value |
|---|---|
| Backbone | `dinov3-vits16` (`vit_small_patch16_dinov3`), embed dim 384, ~21M params |
| Head | `nn.Linear(384, 8)` (weights + bias) |
| Val acc | ~0.95 (image size 160) |
| Checkpoint | `models/trained/dino-single-dinov3-vits16/best.pt` — **head-only** (`head_state_dict`: `weight[8,384]`, `bias[8]`) |
| Backbone weights | `models/dinov3_src/dinov3-vits16-pretrain-lvd1689m/model.safetensors` |
| Preprocessing | resize to **160×160** (bilinear) → to tensor → ImageNet normalize (mean `0.485,0.456,0.406`, std `0.229,0.224,0.225`) |
| Forward | `backbone.embed(x)` (CLS token `[B,384]`) → `head` → `[B,8]` logits |
| Classes | `["1","2","5","10","20","50","100","200"]` cents (index 0..7) |

The checkpoint is **head-only** (the frozen backbone is excluded), so the export
script rebuilds the backbone, loads the safetensors into it, then loads the head.
Input resolution is fixed at **160** to match training exactly (any multiple of
16 works).

## Runtime

**ONNX Runtime Mobile**, one `.onnx` model, backend selected at runtime. Why not
LiteRT / ExecuTorch: the ONNX export already works and matches PyTorch to ~1e-6,
and the graph uses only standard ops (`MatMul`, `Gemm`, `LayerNormalization`,
`Softmax`, `Erf`, `Conv`), all supported by ONNX Runtime on Android. ONNX Runtime
on Android is a single Maven dependency (`onnxruntime-android`) with a documented
`OrtSession` API — no custom C++/NDK build.

Two execution providers are exposed (in order):

1. **CPU** — XNNPACK. Guaranteed baseline; works everywhere.
2. **GPU** — NNAPI delegate. Lets the system route to the Adreno GPU/DSP where
   supported; ViT op coverage is partial, so expect some CPU fallback.

(NPU / Hexagon QNN is out of scope. int8 is only worth it if static quantization
with calibration is added — dynamic int8 degrades a ViT.)

## Export pipeline

`scripts/export_onnx.py` (all local, no cloud):

```
PyTorch model (frozen DINOv3 backbone + linear head)
    -> export ONNX   (torch.onnx.export, CLS-token path, input [1,3,160,160])
    -> parity check  (onnxruntime CPU vs PyTorch on real crops)
    -> optional fp16 / int8 quantization for size + speed on-device
```

The input is an **already-normalized** `[1,3,160,160]` float tensor — ImageNet
mean/std stays in the app. Weights are inlined into one `.onnx` (no external
`.data` sidecar). Extra packages needed (not in the core deps):
`onnx onnxscript onnxruntime onnxconverter-common`.

```bash
uv run python scripts/export_onnx.py                     # fp32
uv run python scripts/export_onnx.py --quantize fp16     # halve the size
uv run python scripts/export_onnx.py --quantize int8     # small but degrades ViT
```

Variants written under `models/trained/dino-single-dinov3-vits16/`:

| file | dtype | size | parity vs PyTorch |
|---|---|---|---|
| `model.onnx` | fp32 | 87 MB | 8/8 agree, max\|Δ\|≈5e-6 |
| `model_fp16.onnx` | fp16 | 44 MB | 8/8 agree, max\|Δ\|≈9e-3 (needs fp16 input) |
| `model_int8.onnx` | int8 | 22 MB | 7/8 agree, max\|Δ\|≈2.2 (use only with static quant) |

The **`model.onnx`** (fp32) is what the app bundles into `android/.../assets/`.

## App architecture

```
flutter-app/
  lib/
    main.dart           # UI: pick/photo a crop, pick backend, run inference, show result
    inference.dart      # InferenceResult + CoinInference (thin MethodChannel wrapper)
  android/app/src/main/kotlin/com/coincntr/coin_cntr/MainActivity.kt
                        # native ONNX Runtime wrapper + MethodChannel handler
  android/app/src/main/assets/model.onnx    # bundled model (git-ignored)
  assets/test/          # bundled crops + manifest for the integration test
```

- **Flutter (Dart)** handles the UI, image selection / photo capture (via
  `image_picker`), and calls the native module. It does **not** preprocess the
  image — it passes raw image bytes to native.
- **Native Kotlin** (`MainActivity.kt`) loads `model.onnx`, creates an
  `OrtSession` with the selected execution provider (CPU/XNNPACK or GPU/NNAPI),
  and runs inference. It also does the preprocessing (resize + ImageNet
  normalize) and EXIF orientation, returning `(classIndex, logits, inferMs,
  preprocessMs, totalMs)`.
- **MethodChannel** (`coin_infer`) exposes:
  - `availableBackends()` → `["cpu", "gpu"]`
  - `init(backend)` → build/load the session with a backend (returns the active
    backend, since `"gpu"` may fall back to CPU when NNAPI is unavailable)
  - `infer(bytes)` → `{index, logits, inferMs, preprocessMs, totalMs}`
  - `dispose()` → release the session

A small Kotlin module is needed because ONNX Runtime's execution providers
(XNNPACK/NNAPI) are configured in native code; Flutter has no first-class plugin
for selecting delegates.

## Build, run and test

```bash
cd flutter-app
flutter pub get
flutter build apk --debug        # then: adb install build/app/outputs/flutter-apk/app-debug.apk
```

- **Unit tests:** `flutter test` (`test/inference_test.dart` — class-label
  mapping, result parsing; `test/widget_test.dart`).
- **On-device integration:** `flutter test integration_test/inference_test.dart -d <device>`
  — runs the real native ONNX Runtime module on a set of bundled single-coin
  crops and checks that the on-device prediction matches the Python ONNX
  reference (`assets/test/manifest.json`).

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

- **M1 — Export:** done. `model.onnx` (ViT-S/16, fp32, `[1,3,160,160]`)
  produced and parity-verified against PyTorch (8/8 crops agree, max|Δ|≈5e-6);
  fp16 variant also produced.
- **M2 — CPU baseline:** done. App builds & runs; native module + Dart channel
  work; the bundled crops match the Python ONNX reference on the emulator; the
  UI end-to-end photo-pick → classify works. Recorded on the emulator (software
  GPU): ~210 ms inference / ~225 ms total.
- **M3 — GPU (NNAPI):** implemented in code (the `"gpu"` backend adds the NNAPI
  delegate and the UI exposes a CPU/GPU selector), but the CPU-vs-GPU latency /
  accuracy delta still needs measuring on the **physical Samsung S25** (the
  emulator has no NPU and only a software GPU).
- **M4 — dropped:** NPU (Hexagon/QNN) out of scope; int8 only if static
  quantization with calibration is added.

> The app is a **functional test**, not a product. The ViT is small (~21M params,
> 160×160), so CPU XNNPACK on the Snapdragon 8 Elite should run it in well under
> ~50 ms — GPU is a "nice to have", not required, for a coin classifier.

## Key files

| File | Purpose |
|------|---------|
| `flutter-app/lib/main.dart` | UI + inference flow. |
| `flutter-app/lib/inference.dart` | `InferenceResult` + `CoinInference` channel wrapper. |
| `flutter-app/android/app/src/main/kotlin/com/coincntr/coin_cntr/MainActivity.kt` | Native ONNX Runtime session + preprocessing + MethodChannel. |
| `flutter-app/android/app/src/main/assets/model.onnx` | Bundled model (git-ignored; regenerate with `scripts/export_onnx.py`). |
| `flutter-app/integration_test/inference_test.dart` | On-device parity test vs the Python ONNX reference. |
| `scripts/export_onnx.py` | Exports the PyTorch model to ONNX and checks parity. |
