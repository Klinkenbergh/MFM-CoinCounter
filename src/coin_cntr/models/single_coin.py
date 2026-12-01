"""The ``dino-single`` model: a linear head on top of a frozen DINOv3 ViT-B/16.

This is the example single-coin classifier. It is one file per model — to add a
new model, create a sibling module that calls :func:`register_model`.
"""

from __future__ import annotations

from coin_cntr.models.base import ModelSpec, register_model

register_model(
    ModelSpec(
        name="dino-single",
        description="Linear head on top of a frozen DINOv3 ViT-B/16 (single-coin crops).",
        backbone="dinov3-vitb16",
        num_classes=8,
    )
)
