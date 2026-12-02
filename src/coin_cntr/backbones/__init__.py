"""Backbone registry and factory.

A backbone is registered under a short name (e.g. ``"dinov3-vitb16"``). The
factory is a callable ``(weights_path, device) -> Backbone``. Registering a new
backbone makes it available to the model registry and the CLI without touching
the rest of the code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from coin_cntr.backbones.base import Backbone
from coin_cntr.backbones import dinov3

# name -> factory(weights_path, device) -> Backbone
_BACKBONES: dict[str, Callable[[Path | None, torch.device], Backbone]] = {}


def register_backbone(name: str) -> Callable[[Callable], Callable]:
    """Register a backbone factory under ``name`` (usable as a decorator)."""

    def decorator(factory: Callable) -> Callable:
        if name in _BACKBONES:
            raise ValueError(f"Backbone '{name}' is already registered")
        _BACKBONES[name] = factory
        return factory

    return decorator


def build_backbone(name: str, weights_path: Path | None, device: torch.device) -> Backbone:
    """Build a registered backbone by name."""
    if name not in _BACKBONES:
        raise KeyError(
            f"Unknown backbone '{name}'. Available: {sorted(_BACKBONES)}"
        )
    return _BACKBONES[name](weights_path, device)


def available_backbones() -> list[str]:
    return sorted(_BACKBONES)


# Register the built-in backbones (one per DINOv3 size).
for _name, _timm_model in dinov3.DINOV3_MODELS.items():
    register_backbone(_name)(dinov3.make_build(_timm_model))

__all__ = [
    "Backbone",
    "build_backbone",
    "available_backbones",
    "register_backbone",
]
