"""DINOv3 ViT-B/16 backbone, provided by ``timm``.

The architecture is taken from the well-established ``timm`` library (DINOv3 is
supported since v1.0.20). We only load the pretrained checkpoint (in the Meta
checkpoint format) into the timm model and wrap it in a :class:`Backbone`
adapter.
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn

from coin_cntr.backbones.base import Backbone

# DINOv3 ViT-B/16 in timm. The plain (non-``qkvb``) variant has QKV bias disabled,
# which matches the original weights (their QKV biases are all zero).
DINOV3_MODEL = "vit_base_patch16_dinov3"


def _map_key(key: str) -> str:
    """Map a Meta checkpoint key to the equivalent ``timm`` key."""
    if key == "storage_tokens":
        return "reg_token"
    if ".ls1.gamma" in key:
        return key.replace(".ls1.gamma", ".gamma_1")
    if ".ls2.gamma" in key:
        return key.replace(".ls2.gamma", ".gamma_2")
    return key


# Keys present in the Meta checkpoint that timm does not need: they are either
# unused at inference time (mask_token), recomputed internally (rope_embed), or
# zero (qkv.bias / bias_mask).
_DROPPED_SUBSTRINGS = ("mask_token", "rope_embed", "attn.qkv.bias")


def load_weights(model: nn.Module, weights_path: Path, device: torch.device) -> None:
    """Load the Meta DINOv3 checkpoint into a timm model.

    Raises
    ------
    RuntimeError
        If any required key is missing from the checkpoint.
    """
    state_dict = torch.load(weights_path, map_location=device)
    target = model.state_dict()

    mapped = {}
    dropped = []
    for key, value in state_dict.items():
        if any(s in key for s in _DROPPED_SUBSTRINGS):
            dropped.append(key)
            continue
        mapped_key = _map_key(key)
        if mapped_key in target and target[mapped_key].shape == value.shape:
            mapped[mapped_key] = value
        else:
            dropped.append(key)

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing:
        raise RuntimeError(f"Missing backbone keys: {list(missing)[:10]}")
    if unexpected:
        raise RuntimeError(f"Unexpected backbone keys: {list(unexpected)[:10]}")
    if dropped:
        print(f"[backbone] dropped {len(dropped)} keys (unused/zero): {dropped[:6]} ...")


def build(weights_path: Path | None, device: torch.device) -> Backbone:
    """Build the DINOv3 ViT-B/16 backbone and (optionally) load pretrained weights."""
    model = timm.create_model(DINOV3_MODEL, pretrained=False, num_classes=0).to(device)
    if weights_path is not None:
        load_weights(model, weights_path, device)
    model.eval()
    return Backbone(model, embed_dim=model.embed_dim, cls_index=0)
