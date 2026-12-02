"""Model definitions and registry.

A **model** is a backbone plus a head, described by a :class:`ModelSpec` and
registered by a short name (the CLI subcommand, e.g. ``"dino-single"``). Each
concrete model lives in its own file under :mod:`coin_cntr.models` and registers
itself; importing :mod:`coin_cntr.models` discovers them all.

The registry is intentionally small so a new model is just a new module that
calls :func:`register_model`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from coin_cntr.backbones import build_backbone
from coin_cntr.config import TrainConfig, infer_backbone_from_weights


@dataclass(frozen=True)
class ModelSpec:
    """Description of a trainable model.

    Attributes
    ----------
    name:
        Unique CLI subcommand / output-directory name (e.g. ``"dino-single"``).
    description:
        Short human-readable description shown in ``--help``.
    backbone:
        Key into the backbone registry (e.g. ``"dinov3-vitb16"``).
    num_classes:
        Number of output classes.
    task:
        The task type, ``"classification"`` or ``"segmentation"``. This drives
        the loss/metric used by the training loop and the transform the CLI
        builds for the dataset.
    build:
        Optional ``(config, device) -> nn.Module`` factory. If omitted,
        :func:`build_model` wraps the backbone in a :class:`CoinClassifier`.
    """

    name: str
    description: str
    backbone: str
    num_classes: int
    task: str = "classification"
    build: Callable[[TrainConfig, torch.device], nn.Module] | None = None


class CoinClassifier(nn.Module):
    """A backbone (frozen by default) with a small linear head on top.

    The image representation is taken from the backbone's ``embed`` method (the
    CLS token for DINOv3). When the backbone is frozen, its forward pass is
    wrapped in ``torch.no_grad()`` for efficiency.
    """

    #: Task tag consumed by the training loop / CLI.
    task = "classification"

    def __init__(self, backbone, num_classes: int = 8, freeze: bool = True):
        super().__init__()
        self.backbone = backbone
        self.backbone_frozen = freeze
        self.head = nn.Linear(backbone.embed_dim, num_classes)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        if self.backbone_frozen:
            with torch.no_grad():
                feat = self.backbone.embed(x)
        else:
            feat = self.backbone.embed(x)
        return self.head(feat)


_MODELS: dict[str, ModelSpec] = {}


def register_model(spec: ModelSpec) -> ModelSpec:
    """Register a :class:`ModelSpec` under its ``name``."""
    if spec.name in _MODELS:
        raise ValueError(f"Model '{spec.name}' is already registered")
    _MODELS[spec.name] = spec
    return spec


def get_model(name: str) -> ModelSpec:
    if name not in _MODELS:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(_MODELS)}")
    return _MODELS[name]


def available_models() -> list[str]:
    return sorted(_MODELS)


def build_model(name: str, config: TrainConfig, device: torch.device) -> nn.Module:
    """Build a model from a registered spec and a config.

    If the spec provides a custom ``build`` factory it is used; otherwise the
    backbone is wrapped in a :class:`CoinClassifier`. When
    ``config.unfreeze_backbone`` is set, the backbone parameters are made
    trainable (they are frozen by default).
    """
    spec = get_model(name)
    if spec.build is not None:
        return spec.build(config, device).to(device)

    # Prefer an explicit ``--backbone``; otherwise infer the variant from the
    # weights path (e.g. a safetensor dir that names the variant); otherwise use
    # the model's default backbone.
    backbone_name = config.backbone or infer_backbone_from_weights(config.weights) or spec.backbone
    backbone = build_backbone(backbone_name, config.weights, device)
    model = CoinClassifier(
        backbone, num_classes=spec.num_classes, freeze=not config.unfreeze_backbone
    )
    if config.unfreeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad_(True)
    return model.to(device)
