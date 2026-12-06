#!/usr/bin/env python
"""Regenerate the Flutter integration-test manifest.

The on-device integration test
(``flutter-app/integration_test/inference_test.dart``) bundles a set of single-coin
crops (``flutter-app/assets/test/test_*.jpg``) and, for each shipped model, compares the
on-device ONNX prediction to a **reference prediction computed on the host** with Python
ONNX Runtime. Those references live in ``flutter-app/assets/test/manifest.json``.

This script regenerates that manifest after the app models are (re)exported: for every
model in ``APP_MODELS`` it runs the exported static ONNX on each bundled crop with the same
aspect-preserving + edge-pad preprocessing the app uses, and writes the predicted class into
a per-model reference field (``reference_primary`` / ``reference_static``). The ``class`` /
``class_name`` (truth) and ``file`` fields are preserved from the existing manifest.

Usage
-----
    uv run python scripts/build_test_manifest.py

Requires the models to already be exported by ``scripts/build_app_models.py`` (the ONNX
files under ``flutter-app/android/app/src/main/assets/models/<id>/model.onnx``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from coin_cntr.data.transforms import build_transforms

#: model id -> manifest reference field (must match the app's integration test).
REFERENCE_FIELD = {
    "dino-single-s-dyn512-e10-r3": "reference_primary",
    "dino-single-s-s256-e5-r3": "reference_static",
}

#: Where the exported ONNX models live (app assets).
APP_ASSETS = Path("flutter-app/android/app/src/main/assets")
#: The bundled test crops + manifest.
TEST_DIR = Path("flutter-app/assets/test")


def main() -> int:
    manifest_path = TEST_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    for model_id, ref_field in REFERENCE_FIELD.items():
        onnx_path = APP_ASSETS / "models" / model_id / "model.onnx"
        if not onnx_path.exists():
            print(f"[manifest] skip {model_id}: no ONNX at {onnx_path}")
            continue

        # Determine the model's fixed input size from the ONNX graph.
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_shape = sess.get_inputs()[0].shape
        size = int(in_shape[-1])  # [1, 3, size, size]
        transform = build_transforms(size)
        in_name = sess.get_inputs()[0].name
        print(f"[manifest] {model_id} ({ref_field}) @ {size}px from {onnx_path}")

        for entry in manifest:
            img = Image.open(TEST_DIR / entry["file"]).convert("RGB")
            x = transform(img).unsqueeze(0).numpy()
            logits = sess.run(None, {in_name: x})[0]
            entry[ref_field] = int(logits.argmax(axis=1)[0])

    # Drop the stale reference fields from the previous (two-model) manifest.
    for entry in manifest:
        entry.pop("reference_fixed", None)
        entry.pop("reference_dyn", None)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[manifest] wrote {manifest_path} "
          f"({len(manifest)} crops, {len(REFERENCE_FIELD)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
