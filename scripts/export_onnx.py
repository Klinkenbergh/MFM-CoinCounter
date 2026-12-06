#!/usr/bin/env python
"""Export the ``dino-single`` model to ONNX (for ONNX Runtime Mobile) and check parity.

Pipeline (all local, no cloud):

    PyTorch model (frozen DINOv3 backbone + linear head)
        -> ONNX  (torch.onnx.export, CLS-token path, [1,3,H,W])
        -> parity check  (onnxruntime CPU vs PyTorch on real crops)
        -> optional fp16 / int8 quantization for size + speed on-device

The exported model takes an **already-normalized** ``[1,3,H,W]`` float tensor
(ImageNet mean/std applied by the app), matching training exactly. See
``agents/flutter-app/app.md`` for the app and export pipeline.

Usage
-----
    uv run python scripts/export_onnx.py
    uv run python scripts/export_onnx.py --out models/trained/dino-single-dinov3-vits16/model.onnx
    uv run python scripts/export_onnx.py --quantize fp16
    uv run python scripts/export_onnx.py --quantize int8

Extra packages needed (not in the project's core deps)::

    uv pip install onnx onnxscript onnxruntime onnxconverter-common
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from coin_cntr.checkpoint import apply_checkpoint, load_checkpoint
from coin_cntr.config import TrainConfig
from coin_cntr.data.single_coin import CLASS_NAMES
from coin_cntr.data.single_coin import SingleCoinDataset
from coin_cntr.data.transforms import build_transforms
from coin_cntr.models import build_model


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model_from_checkpoint(checkpoint_path: Path, device: torch.device):
    """Build the model from a head-only checkpoint (backbone rebuilt from weights)."""
    ckpt = load_checkpoint(checkpoint_path, device)
    cfg = TrainConfig.from_dict(ckpt["config"])
    model = build_model(ckpt["model_name"], cfg, device)
    apply_checkpoint(model, ckpt)
    model.eval()
    return model, cfg


# --------------------------------------------------------------------------- #
# ONNX export
# --------------------------------------------------------------------------- #
def export_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    img_size: int,
    batch: int,
) -> None:
    """Export the model to ONNX with a fixed ``[batch,3,img_size,img_size]`` input.

    The weights are inlined into a single ``.onnx`` file (no external ``.data``
    sidecar), so the model can be bundled as one Android asset.
    """
    import onnx

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(batch, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        # Keep the batch dimension static so the on-device graph is a clean
        # ``[1,3,H,W] -> [1,C]`` mapping (better for the mobile runtime).
        dynamic_axes=None,
    )
    # Inline any external-data weights into the single .onnx file.
    loaded = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save(loaded, str(onnx_path), save_as_external_data=False)
    sidecar = onnx_path.with_name(onnx_path.name + ".data")
    if sidecar.exists():
        sidecar.unlink()
    print(f"[export] wrote ONNX to {onnx_path}")


# --------------------------------------------------------------------------- #
# Quantization (optional)
# --------------------------------------------------------------------------- #
def quantize_fp16(onnx_path: Path, out_path: Path) -> None:
    """Convert the ONNX model to float16 (halves size; small accuracy impact)."""
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(onnx_path))
    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_fp16, str(out_path))
    print(f"[quant] wrote fp16 ONNX to {out_path}")


def quantize_int8(onnx_path: Path, out_path: Path) -> None:
    """Dynamic int8 quantization of the weights (large size + speed win)."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(onnx_path),
        str(out_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    print(f"[quant] wrote int8 ONNX to {out_path}")


# --------------------------------------------------------------------------- #
# Parity check
# --------------------------------------------------------------------------- #
def run_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    dataset_root: Path,
    img_size: int,
    device: torch.device,
    n_samples: int,
) -> None:
    """Compare PyTorch vs ONNX Runtime logits on a few real coin crops."""
    import onnxruntime as ort

    transform = build_transforms(img_size)
    ds = SingleCoinDataset(dataset_root, transform=transform, seed=0)
    n = min(n_samples, len(ds))
    if n == 0:
        raise RuntimeError(f"No samples in {dataset_root}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    max_abs = 0.0
    mean_abs = 0.0
    agree = 0
    print(f"[parity] comparing {n} crops ({len(ds)} available in dataset)")
    for i in range(n):
        x, label = ds[i]
        xb = x.unsqueeze(0).to(device)
        with torch.no_grad():
            logits_torch = model(xb).cpu().numpy()

        logits_onnx = sess.run(None, {in_name: xb.cpu().numpy()})[0]

        diff = np.abs(logits_torch - logits_onnx)
        max_abs = max(max_abs, float(diff.max()))
        mean_abs += float(diff.mean())
        if int(logits_torch.argmax()) == int(logits_onnx.argmax()):
            agree += 1

        pred = int(logits_onnx.argmax())
        print(
            f"  crop {i}: true={CLASS_NAMES[label]:>3} "
            f"torch={CLASS_NAMES[int(logits_torch.argmax())]:>3} "
            f"onnx={CLASS_NAMES[pred]:>3} "
            f"max|Δ|={float(diff.max()):.2e}"
        )

    mean_abs /= n
    print(f"[parity] top-1 agreement: {agree}/{n}")
    print(f"[parity] logits max|Δ|={max_abs:.3e}  mean|Δ|={mean_abs:.3e}")
    if agree < n:
        print(f"[parity] WARNING: {n - agree} crops disagree on argmax", file=sys.stderr)
    if max_abs > 1e-2:
        print(f"[parity] WARNING: logits differ by >1e-2", file=sys.stderr)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _default_out() -> Path:
    return Path("models/trained/dino-single-dinov3-vits16/model.onnx")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/trained/dino-single-dinov3-vits16/best.pt"),
        help="Head-only checkpoint to export (default: the dino-single vits16 best.pt).",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=_default_out(),
        help="Where to write the .onnx (default: models/trained/dino-single-dinov3-vits16/model.onnx).",
    )
    parser.add_argument(
        "--quantize",
        choices=["none", "fp16", "int8"],
        default="none",
        help="Optionally quantize the exported model (default: none = fp32).",
    )
    parser.add_argument("--img-size", type=int, default=None,
                        help="Input resolution (default: the checkpoint's img_size, 160).")
    parser.add_argument("--batch", type=int, default=1, help="Batch size (default: 1).")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/euro-coins-dataset"),
                        help="Dataset root for the parity check.")
    parser.add_argument("--parity-samples", type=int, default=4,
                        help="Number of crops to compare (default: 4).")
    parser.add_argument("--device", type=str, default="cpu", help="Device for the PyTorch model (default: cpu).")
    parser.add_argument("--skip-parity", action="store_true", help="Only export; skip the parity check.")
    args = parser.parse_args(argv)

    device = torch.device(args.device)

    print(f"[export] building model from {args.checkpoint} on {device}")
    model, cfg = build_model_from_checkpoint(args.checkpoint, device)
    img_size = cfg.img_size if args.img_size is None else args.img_size
    print(f"[export] backbone={cfg.backbone}  img_size={img_size}  classes={len(CLASS_NAMES)}")

    export_onnx(model, args.out, img_size, args.batch)

    if args.quantize != "none":
        if args.quantize == "fp16":
            quantize_fp16(args.out, args.out.with_name(args.out.stem + "_fp16.onnx"))
        else:
            quantize_int8(args.out, args.out.with_name(args.out.stem + "_int8.onnx"))

    if not args.skip_parity:
        run_parity(model, args.out, args.dataset, img_size, device, args.parity_samples)

    print(f"[export] done -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
