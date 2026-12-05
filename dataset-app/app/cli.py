"""CLI for the dataset labeling tool.

Subcommands:
    detect  <image> [--out annotated.jpg] [--config cfg.json]
    test    <dataset> [--obb] [--split train|val|test] [--limit N] [--json out.json] [--config cfg.json]
    export  [--source raw-images] [--labels working/labels] [--out custom-coin-ds] [--copy]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.color import ColorConfig, classify_group
from app.core.detection import DetectionConfig, crop_circle, detect_coins
from app.core.evaluate import evaluate_dataset, format_metrics
from app.core.labels import Detection, export_dataset
from app.core.visualize import save_annotated


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _custom_ds() -> Path:
    return _repo_root() / "datasets" / "custom-coin-ds"


def _default_raw_images() -> Path:
    return _custom_ds() / "raw-images"


def _default_working_labels() -> Path:
    return _repo_root() / "dataset-app" / "data" / "labels"


def _load_configs(config_path: str | None) -> tuple[DetectionConfig, ColorConfig]:
    detection = DetectionConfig()
    color = ColorConfig()
    if config_path:
        raw = json.loads(Path(config_path).read_text())
        detection = DetectionConfig(**raw.get("detection", {}))
        color = ColorConfig(**raw.get("color", {}))
    return detection, color


def cmd_detect(args: argparse.Namespace) -> int:
    from app.core.evaluate import load_rgb

    detection, color = _load_configs(args.config)
    rgb = load_rgb(Path(args.image))
    dets = detect_coins(rgb, detection)
    for det in dets:
        det.group = classify_group(crop_circle(rgb, det.cx, det.cy, det.r), color)
    for det in dets:
        print(f"  cx={det.cx:8.1f} cy={det.cy:8.1f} r={det.r:6.1f} conf={det.confidence:.3f} group={det.group}")
    print(f"Detected {len(dets)} coins in {Path(args.image).name}.")
    if args.out:
        save_annotated(rgb, dets, Path(args.out))
        print(f"Saved annotated image to {args.out}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    detection, color = _load_configs(args.config)
    metrics = evaluate_dataset(
        Path(args.dataset),
        obb=args.obb,
        split=args.split,
        detection_config=detection,
        color_config=color,
        iou_threshold=args.iou,
        limit=args.limit,
    )
    print(format_metrics(metrics))
    if args.json:
        out = Path(args.json)
        out.write_text(
            json.dumps(
                {
                    "detection": {
                        "tp": metrics.detection.tp,
                        "fp": metrics.detection.fp,
                        "fn": metrics.detection.fn,
                        "precision": metrics.detection.precision,
                        "recall": metrics.detection.recall,
                    },
                    "classification": {
                        "accuracy": metrics.classification.accuracy,
                        "total": metrics.classification.total,
                        "confusion": metrics.classification.confusion,
                    },
                    "center_error": metrics.center_error,
                    "n_images": metrics.n_images,
                },
                indent=2,
            )
        )
        print(f"Wrote metrics to {args.json}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    source = Path(args.source)
    labels = Path(args.labels)
    out = Path(args.out)
    summary = export_dataset(
        source, labels, out, copy_images=args.copy, include_undone=args.include_undone
    )
    print(
        f"Exported {summary['written']} labeled images to {out} "
        f"(skipped {summary['skipped']} unlabeled/empty, "
        f"{summary['not_done']} not marked done)."
    )
    if not args.copy:
        print(f"  'images' is a symlink to {source.resolve()}; use --copy to copy files.")
    return 0


def cmd_scenes(args: argparse.Namespace) -> int:
    from app.core.correspondence import suggest_scenes

    raw = Path(args.raw)
    stems = sorted(
        p.stem for p in raw.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    scenes = suggest_scenes(stems, gap_seconds=args.gap)
    print(f"{len(stems)} images -> {len(scenes)} suggested scenes (gap > {args.gap}s):")
    for i, sc in enumerate(scenes):
        print(f"  scene {i}: {len(sc)} imgs  {sc[0]} .. {sc[-1]}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from app.core.cache import config_hash
    from app.core.correspondence import analyze_scene, suggest_scenes

    detection, color = _load_configs(args.config)
    raw = Path(args.raw)
    stems = sorted(
        p.stem for p in raw.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    scene_id = args.scene_id
    # Find the scene by id from the auto-suggestion (or use the stems directly).
    scenes = suggest_scenes(stems, gap_seconds=args.gap)
    idx = int(scene_id)
    if idx < 0 or idx >= len(scenes):
        print(f"no scene {scene_id}; have {len(scenes)} scenes")
        return 1
    scene_stems = scenes[idx]
    reference = args.reference or scene_stems[0]

    # Optional rough annotations: {stem: [{cx, cy, r}, ...]} refine detection.
    rough_labels = None
    if args.rough:
        rough_labels = json.loads(Path(args.rough).read_text())
        print(f"  rough: { {k: len(v) for k, v in rough_labels.items()} }")

    ch = config_hash(detection, color)
    res = analyze_scene(
        scene_id, scene_stems, reference, raw, detection, color, ch,
        rough_labels=rough_labels,
    )
    print(f"scene {scene_id}: {len(scene_stems)} images, reference={reference}")
    print(f"  stats: {res.stats}")
    print(f"  low_inlier: {res.low_inlier}")
    print(f"  low_support: {res.low_support}")
    print(f"  coin_support: {res.coin_support}")
    for stem in scene_stems:
        sources = [c.source for c in res.views[stem]]
        print(
            f"  {stem}: {len(sources)} coins "
            f"(matched={sources.count('matched')} projected={sources.count('projected')} "
            f"unmatched={sources.count('unmatched')} detected={sources.count('detected')})"
        )
        if stem in res.homographies:
            print(f"      homography saved (H={len(res.homographies[stem]['H'])} floats)")
    if args.dump_geometry:
        _dump_geometry(res, Path(args.dump_geometry))
    return 0


def cmd_rematch(args: argparse.Namespace) -> int:
    """Re-run cross-view matching on a scene's not-done images (no re-detection)."""
    from app.core.cache import config_hash
    from app.core.correspondence import rematch_scene, suggest_scenes
    from app.core.labels import read_working_state, write_working_state

    detection, color = _load_configs(args.config)
    raw = Path(args.raw)
    labels_dir = Path(args.labels)
    stems = sorted(
        p.stem for p in raw.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    scenes = suggest_scenes(stems, gap_seconds=args.gap)
    idx = int(args.scene_id)
    if idx < 0 or idx >= len(scenes):
        print(f"no scene {args.scene_id}; have {len(scenes)} scenes")
        return 1
    scene_stems = scenes[idx]
    reference = args.reference or scene_stems[0]

    labels_by_stem: dict[str, list[Detection]] = {}
    done_stems: set[str] = set()
    for stem in scene_stems:
        dets, done = read_working_state(labels_dir / f"{stem}.json")
        labels_by_stem[stem] = dets
        if done:
            done_stems.add(stem)

    targets = [s for s in scene_stems if s != reference and s not in done_stems]
    print(f"scene {args.scene_id}: {len(scene_stems)} images, reference={reference}, "
          f"{len(done_stems)} done, re-matching {len(targets)}")
    ch = config_hash(detection, color)
    updated, matched, skipped = rematch_scene(
        args.scene_id, scene_stems, reference, raw, detection, color, ch,
        labels_by_stem, done_stems=done_stems, snap_tol_frac=args.snap_tol_frac,
    )
    for stem, dets in updated.items():
        _, done = read_working_state(labels_dir / f"{stem}.json")
        write_working_state(labels_dir / f"{stem}.json", dets, done)
    print(f"  assigned {matched} coin(s), {skipped} image(s) skipped (no homography).")
    for stem in scene_stems:
        n = sum(1 for d in updated[stem] if d.id is not None and d.denom is not None)
        print(f"  {stem}: {n}/{len(updated[stem])} labeled"
              + (" [done]" if stem in done_stems else ""))
    return 0


def _dump_geometry(res, out: Path) -> None:
    """Write the scene's homographies, per-coin ellipses and support to ``out``."""
    payload = {
        "scene_id": res.scene_id,
        "reference": res.reference,
        "homographies": res.homographies,
        "coin_support": res.coin_support,
        "low_support": res.low_support,
        "views": {
            stem: [
                {
                    "source": v.source,
                    "cx": v.cx,
                    "cy": v.cy,
                    "r": v.r,
                    "ellipse": v.ellipse,
                    "similarity": v.similarity,
                }
                for v in views
            ]
            for stem, views in res.views.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"  geometry dumped to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dataset-app", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_detect = sub.add_parser("detect", help="Run circle detection + color pre-classification on one image.")
    p_detect.add_argument("image", help="Path to an image file.")
    p_detect.add_argument("--out", help="Optional path to save an annotated image.")
    p_detect.add_argument("--config", help="Optional JSON config overrides.")
    p_detect.set_defaults(func=cmd_detect)

    p_test = sub.add_parser("test", help="Evaluate detection + color on a pre-labeled dataset.")
    p_test.add_argument("dataset", help="Path to a labeled dataset (raw YOLO or Roboflow OBB).")
    p_test.add_argument("--obb", action="store_true", help="Dataset is a Roboflow OBB detection dataset.")
    p_test.add_argument("--split", default="test", choices=["train", "val", "test"], help="OBB split to evaluate.")
    p_test.add_argument("--limit", type=int, default=None, help="Evaluate only the first N images.")
    p_test.add_argument("--iou", type=float, default=0.5, help="IoU threshold for matching detections to GT boxes.")
    p_test.add_argument("--json", help="Optional path to write metrics as JSON.")
    p_test.add_argument("--config", help="Optional JSON config overrides.")
    p_test.set_defaults(func=cmd_test)

    p_export = sub.add_parser("export", help="Assemble a final YOLO dataset from working labels.")
    p_export.add_argument("--source", default=str(_default_raw_images()), help="Source raw-images dir.")
    p_export.add_argument("--labels", default=str(_default_working_labels()), help="Working labels dir.")
    p_export.add_argument("--out", default=str(_custom_ds()), help="Output dataset root.")
    p_export.add_argument("--copy", action="store_true", help="Copy images instead of symlinking.")
    p_export.add_argument("--include-undone", action="store_true", help="Export images not marked done.")
    p_export.set_defaults(func=cmd_export)

    p_scenes = sub.add_parser("scenes", help="List the auto-suggested scene grouping.")
    p_scenes.add_argument("--raw", default=str(_default_raw_images()), help="Source raw-images dir.")
    p_scenes.add_argument("--gap", type=float, default=15.0, help="Gap (seconds) to split scenes.")
    p_scenes.set_defaults(func=cmd_scenes)

    p_analyze = sub.add_parser("analyze", help="Run cross-view correspondence on one scene.")
    p_analyze.add_argument("scene_id", help="Index of the scene to analyze.")
    p_analyze.add_argument("--raw", default=str(_default_raw_images()), help="Source raw-images dir.")
    p_analyze.add_argument("--gap", type=float, default=15.0, help="Gap (seconds) to split scenes.")
    p_analyze.add_argument("--reference", help="Reference stem (default: scene's first image).")
    p_analyze.add_argument("--config", help="Optional JSON config overrides.")
    p_analyze.add_argument("--rough", help="JSON file with rough annotations {stem: [{cx, cy, r}, ...]} to refine detection.")
    p_analyze.add_argument("--dump-geometry", help="Write homographies / per-coin ellipses / support to this JSON path.")
    p_analyze.set_defaults(func=cmd_analyze)

    p_rematch = sub.add_parser("rematch", help="Re-run matching on a scene's not-done images without re-detecting coins.")
    p_rematch.add_argument("scene_id", help="Index of the scene to re-match.")
    p_rematch.add_argument("--raw", default=str(_default_raw_images()), help="Source raw-images dir.")
    p_rematch.add_argument("--labels", default=str(_default_working_labels()), help="Working labels dir.")
    p_rematch.add_argument("--gap", type=float, default=15.0, help="Gap (seconds) to split scenes.")
    p_rematch.add_argument("--reference", help="Reference stem (default: scene's first image).")
    p_rematch.add_argument("--config", help="Optional JSON config overrides.")
    p_rematch.add_argument("--snap-tol-frac", type=float, default=None,
                           help="Snap tolerance as a fraction of the projected coin radius (default: matching tolerance).")
    p_rematch.set_defaults(func=cmd_rematch)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
