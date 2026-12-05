"""Reusable detection / classification / label utilities.

This module is deliberately independent of the FastAPI server so it can be
driven from the CLI, the webapp, or tests.
"""

from app.core.cache import DetectionCache, SceneCache, config_hash
from app.core.color import ColorConfig, classify_group
from app.core.correspondence import (
    SceneResult,
    analyze_scene,
    parse_stem_timestamp,
    propagate,
    propagate_denoms,
    suggest_scenes,
)
from app.core.detection import DetectionConfig, crop_circle, detect_coins
from app.core.labels import (
    CLASS_NAMES,
    DENOM_TO_INDEX,
    DENOMS_IN_GROUP,
    GROUP_OF_DENOM,
    INDEX_TO_DENOM,
    Detection,
    GroundTruth,
    YoloObject,
    detection_to_yolo,
    export_dataset,
    load_ground_truth,
    parse_yolo_line,
    read_working_labels,
    read_working_state,
    read_yolo_labels,
    write_working_labels,
    write_working_state,
    write_working_state_if_not_done,
    write_yolo_labels,
)
from app.core.evaluate import EvalMetrics, evaluate_dataset, format_metrics

__all__ = [
    "CLASS_NAMES",
    "ColorConfig",
    "DENOM_TO_INDEX",
    "DENOMS_IN_GROUP",
    "Detection",
    "DetectionCache",
    "DetectionConfig",
    "EvalMetrics",
    "GROUP_OF_DENOM",
    "GroundTruth",
    "INDEX_TO_DENOM",
    "SceneCache",
    "SceneResult",
    "YoloObject",
    "analyze_scene",
    "classify_group",
    "config_hash",
    "crop_circle",
    "detect_coins",
    "detection_to_yolo",
    "evaluate_dataset",
    "export_dataset",
    "format_metrics",
    "load_ground_truth",
    "parse_stem_timestamp",
    "parse_yolo_line",
    "propagate",
    "propagate_denoms",
    "read_working_labels",
    "read_working_state",
    "read_yolo_labels",
    "suggest_scenes",
    "write_working_labels",
    "write_working_state",
    "write_working_state_if_not_done",
    "write_yolo_labels",
]
