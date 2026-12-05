# Flutter Coin App — Plan

Quick, small test of on-device inference for the single-coin classifier. Goal: get a
real APK on the Samsung S25 that classifies one coin crop and reports **accuracy and
latency**, so we can see whether running this on a phone is worth it.

## 1. Scope

- **Single coin only.** User picks/photos one coin crop -> the app returns the
  denomination (1c/2c/5c/10c/20c/50c/1€/2€).
- **No detection / multi-coin** in this pass. (That's a v2, needs the detection or
  segmentation model.)
- **CPU first, then GPU.** NPU (Hexagon/QNN) is explicitly out of scope for now —
  revisit later if the CPU/GPU numbers are interesting.

## 2. The model we ship

`dino-single` on the **ViT-S/16** backbone (smallest, and best val acc of the three).

| | value |
|---|---|
| Backbone | `dinov3-vits16` (`vit_small_patch16_dinov3`), embed dim 384, ~21M params |
| Head | `nn.Linear(384, 8)` (weights + bias) |
| Val acc | ~0.95 (image size 160) |
| Checkpoint | `models/trained/dino-single-dinov3-vits16/best.pt` — **head-only** (`head_state_dict`: `weight[8,384]`, `bias[8]`) |
| Backbone weights | `models/dinov3_src/dinov3-vits16-pretrain-lvd1689m/model.safetensors` |
| Preprocessing | resize to **160x160** (bilinear) -> to tensor -> ImageNet normalize (mean `0.485,0.456,0.406`, std `0.229,0.224,0.225`) |
| Forward | `backbone.embed(x)` (CLS token `[B,384]`) -> `head` -> `[B,8]` logits |
| Classes | `["1","2","5","10","20","50","100","200"]` cents (index 0..7) |

Notes:
- The trained checkpoint is **head-only** (backbone is frozen and excluded). To export
  we build the backbone, load the safetensors into it, then load the head checkpoint.
- Input resolution is flexible (any multiple of 16). We'll fix it at **160** to match
  training exactly.

## 3. Runtime decision

**ONNX Runtime Mobile, one `.onnx` model, backend selected at runtime.**

Why ONNX Runtime over LiteRT / ExecuTorch:
- **The ONNX export already works** (`torch.onnx.export`) and matches PyTorch to
  ~1e-6 (verified). No conversion to TFLite needed — that was the hardest part of
  the original plan and the source of the most pain (onnx2tf needed ~23 GB RAM;
  litert-torch had a JAX/StableHLO bug).
- The exported graph uses **only standard ops** (`MatMul`, `Gemm`,
  `LayerNormalization`, `Softmax`, `Erf`, `Conv`) — attention is fully decomposed.
  All are supported by ONNX Runtime on Android.
- ONNX Runtime on Android is a single Maven dependency (`onnxruntime-android`) with
  well-documented `OrtSession` API; no custom C++/NDK build.

Execution providers we expose (in order):
1. **CPU** — XNNPACK. Guaranteed baseline; works everywhere.
2. **GPU** — NNAPI. Lets the system route to the Adreno GPU/DSP where supported;
   ViT op coverage is partial, so expect some CPU fallback.
3. (NPU / Hexagon QNN is out of scope, per decision.)

> Note: the ViT is small (21M params, 160×160) — CPU XNNPACK on the Snapdragon 8
> Elite should run it in well under ~50 ms, so GPU is a "nice to have", not
> required, for a coin classifier.

## 4. Model export pipeline

All local, no cloud:

```
PyTorch model (backbone + head)
    -> export ONNX   (torch.onnx.export, CLS-token path, input [1,3,160,160])
    -> (optional) fp16 quantization for size
    -> bundle model.onnx into the Android app assets
```

We have `scripts/export_onnx.py`, which:
1. Builds the `dino-single` model on ViT-S/16 and loads the backbone safetensors.
2. Loads the head checkpoint (`best.pt`).
3. Exports ONNX with a **fixed `[1,3,160,160]`** input (weights inlined into one
   `.onnx`, no external `.data` sidecar). The input is an **already-normalized**
   float tensor — ImageNet mean/std stays in the app.
4. Verifies parity vs PyTorch on a few real crops (default 4).
5. Optionally quantizes: `--quantize fp16` (43 MB, 8/8 agree) or `--quantize int8`
   (22 MB, but **degrades a ViT** — 7/8 on our crops; needs static quantization +
   calibration to be viable).

Model variants produced by the script (all under
`models/trained/dino-single-dinov3-vits16/`):

| file | dtype | size | parity vs PyTorch |
|---|---|---|---|
| `model.onnx` | fp32 | 87 MB | 8/8 agree, max\|Δ\|≈5e-6 |
| `model_fp16.onnx` | fp16 | 44 MB | 8/8 agree, max\|Δ\|≈9e-3 (needs fp16 input) |
| `model_int8.onnx` | int8 | 22 MB | 7/8 agree, max\|Δ\|≈2.2 (use only with static quant) |

## 5. App architecture

```
flutter-app/                     # Flutter project (created with `flutter create`)
  lib/
    main.dart                    # UI: pick/photo a crop, run inference, show result
    inference.dart               # MethodChannel calls into native inference
  android/                       # native Android layer
    app/src/main/java/.../       # Kotlin: ONNX Runtime wrapper + MethodChannel handler
    app/src/main/assets/model.onnx    # bundled model
    app/build.gradle             # com.microsoft.onnxruntime:onnxruntime-android
```

- **Flutter (Dart)** handles UI, image selection/photo capture, and preprocessing
  of the crop (resize to 160×160 + ImageNet normalize) — or passes the raw image
  bytes to native.
- **Native Kotlin module** loads `model.onnx`, creates an `OrtSession` with a chosen
  execution provider (CPU/XNNPACK or NNAPI), runs inference, returns
  `(classIndex, logits, latencyMs)`.
- **MethodChannel** (`coin_infer`) exposes:
  - `init(backend)` — build/load the session with a backend
  - `infer(bytes)` -> `{index, logits, ms}`
  - `availableBackends()` -> list of supported execution providers

We need a small Kotlin module because ONNX Runtime's execution providers
(XNNPACK/NNAPI) are configured in native code; Flutter has no first-class plugin
for selecting delegates.

## 6. Milestones

- [x] **M1 — Export**: `scripts/export_onnx.py` produces `model.onnx` (ViT-S/16,
      fp32, input `[1,3,160,160]`), weights inlined, and verifies parity against
      PyTorch (done: 8/8 crops agree, max|Δ|≈5e-6). fp16 variant also produced.
- [x] **M2 — CPU baseline**: Flutter app + Kotlin module, CPU/XNNPACK backend.
      Pick/photo one coin -> correct denomination, and measure latency on the S25.
      (Done: app builds & runs; native module + Dart channel work; 6 bundled crops
      match the Python ONNX reference on the emulator; UI end-to-end photo-pick ->
      classify works. ~210 ms inference / ~225 ms total on the emulator software
      GPU; real CPU latency needs the physical S25.)
- [ ] **M3 — GPU**: add the NNAPI execution provider, same model file. Compare
      latency & accuracy vs CPU. Report the delta.
- [ ] **M4 — dropped**: NPU (Hexagon/QNN) is out of scope; int8 only if we do
      static quantization with calibration.

## 7. Environment / build

Not handled in this pass (we'll do the sandbox next), but needs to be true to build:
- Flutter SDK + Android SDK (`ANDROID_HOME`, licenses accepted, `build-tools`,
  `platforms;android-3x`).
- JDK 17+.
- Internet for Gradle/Maven downloads (`com.microsoft.onnxruntime:onnxruntime-android`).
- No NDK needed (prebuilt AARs) unless we add custom C++.

Build/install: `flutter build apk` -> `adb install`. USB passthrough into the sandbox
is awkward, so likely build here and install from the host.

### Actual build env (used for M2)

- Flutter `~/fvm/versions/stable` (3.50.1), JDK `java-21-openjdk`,
  `ANDROID_HOME=~/Android/Sdk`, `minSdk=24`.
- `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`, `androidx.exifinterface:1.4.1`.
- `flutter create` namespace/applicationId `com.coincntr.coin_cntr`.
- Impeller disabled in the manifest (`io.flutter.embedding.android.EnableImpeller=false`)
  because Impeller's OpenGLES backend doesn't draw on the emulator's software GPU.
  This does not affect measured inference latency (timed in native code).
- Debug APK builds to `build/app/outputs/flutter-apk/app-debug.apk` (~347 MB debug,
  includes `libonnxruntime.so` for all ABIs + `assets/model.onnx`).

## 8. Risks

- **GPU op coverage**: NNAPI supports MatMul/Softmax/etc. but its transformer op
  coverage is incomplete, so a ViT may partly fall back to CPU — GPU speedup may be
  less than hoped. Mitigation: check the session's log for which ops delegated, and
  tune the export if needed.
- **Conversion parity**: fp16 differs from PyTorch by ~1e-2; we verify against
  Python on a handful of crops before trusting the app's output.
- **Size**: fp32 `.onnx` is ~87 MB (21M params). fp16 halves it to ~44 MB; int8
  (~22 MB) only if we can keep accuracy (needs static quantization + calibration).
