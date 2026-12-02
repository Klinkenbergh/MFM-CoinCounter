"""DINOv3 backbones via ``timm``, supporting multiple sizes and two weight formats.

DINOv3 is a ViT. We take the architecture from the well-established ``timm``
library (DINOv3 is supported since v1.0.20) and load pretrained weights into it.
Two weight formats are supported and detected by file extension:

* **HuggingFace ``safetensors``** checkpoints (the official DINOv3 release,
  ``DINOv3ViTModel``): a directory with ``model.safetensors`` + ``config.json``.
* **Meta ``.pth``** checkpoints (the original DINOv3 release) for backward
  compatibility with existing runs.

Both are mapped onto the same ``timm`` model and wrapped in a
:class:`~coin_cntr.backbones.base.Backbone` adapter.
"""

from __future__ import annotations

import re
from pathlib import Path

import timm
import torch
from torch import nn

from coin_cntr.backbones.base import Backbone

#: Backbone registry name -> ``timm`` model name.
DINOV3_MODELS = {
    "dinov3-vits16": "vit_small_patch16_dinov3",
    "dinov3-vitb16": "vit_base_patch16_dinov3",
    "dinov3-vitl16": "vit_large_patch16_dinov3",
}

# --- Meta checkpoint mapping (backward compat) --------------------------------

# Map a Meta checkpoint key to the equivalent ``timm`` key.
_META_KEY_MAP = {
    "storage_tokens": "reg_token",
}
_META_SUBSTRING_MAP = {
    ".ls1.gamma": ".gamma_1",
    ".ls2.gamma": ".gamma_2",
}

# Keys present in the Meta checkpoint that timm does not need: they are either
# unused at inference time (mask_token), recomputed internally (rope_embed), or
# zero (qkv.bias / bias_mask).
_META_DROPPED_SUBSTRINGS = ("mask_token", "rope_embed", "attn.qkv.bias")


def _map_meta_key(key: str) -> str:
    """Map a Meta checkpoint key to the equivalent ``timm`` key."""
    if key in _META_KEY_MAP:
        return _META_KEY_MAP[key]
    for old, new in _META_SUBSTRING_MAP.items():
        if old in key:
            return key.replace(old, new)
    return key


# --- HuggingFace safetensor mapping -------------------------------------------

# Map a HuggingFace DINOv3 key to ``(timm key, qkv_part)``.
# ``qkv_part`` is ``'q'``/``'k'``/``'v'`` for the fused QKV weight, else ``None``.
# A return of ``(None, None)`` means the key is dropped (unused at inference or a
# zero bias that timm's non-``qkvb`` variant does not have).
def _map_hf_key(key: str) -> tuple[str | None, str | None]:
    if key == "embeddings.cls_token":
        return ("cls_token", None)
    if key == "embeddings.register_tokens":
        return ("reg_token", None)
    if key == "embeddings.patch_embeddings.weight":
        return ("patch_embed.proj.weight", None)
    if key == "embeddings.patch_embeddings.bias":
        return ("patch_embed.proj.bias", None)
    if key == "norm.weight":
        return ("norm.weight", None)
    if key == "norm.bias":
        return ("norm.bias", None)
    if key == "embeddings.mask_token":
        return (None, None)

    m = re.match(r"layer\.(\d+)\.(.+)", key)
    if not m:
        return (None, None)
    n, rest = m.group(1), m.group(2)

    table = {
        "attention.q_proj.weight": (f"blocks.{n}.attn.qkv.weight", "q"),
        "attention.k_proj.weight": (f"blocks.{n}.attn.qkv.weight", "k"),
        "attention.v_proj.weight": (f"blocks.{n}.attn.qkv.weight", "v"),
        "attention.o_proj.weight": (f"blocks.{n}.attn.proj.weight", None),
        "attention.o_proj.bias": (f"blocks.{n}.attn.proj.bias", None),
        # The HF DINOv3 Q/V/K biases are all zero, and timm's non-``qkvb`` variant
        # has no separate Q/V bias, so we drop them.
        "attention.q_proj.bias": None,
        "attention.v_proj.bias": None,
        "attention.k_proj.bias": None,
        "layer_scale1.lambda1": (f"blocks.{n}.gamma_1", None),
        "layer_scale2.lambda1": (f"blocks.{n}.gamma_2", None),
        "mlp.up_proj.weight": (f"blocks.{n}.mlp.fc1.weight", None),
        "mlp.up_proj.bias": (f"blocks.{n}.mlp.fc1.bias", None),
        "mlp.down_proj.weight": (f"blocks.{n}.mlp.fc2.weight", None),
        "mlp.down_proj.bias": (f"blocks.{n}.mlp.fc2.bias", None),
        "norm1.weight": (f"blocks.{n}.norm1.weight", None),
        "norm1.bias": (f"blocks.{n}.norm1.bias", None),
        "norm2.weight": (f"blocks.{n}.norm2.weight", None),
        "norm2.bias": (f"blocks.{n}.norm2.bias", None),
    }
    return table.get(rest) or (None, None)


# --- Weight loaders -----------------------------------------------------------

def load_meta_checkpoint(model: nn.Module, weights_path: Path, device: torch.device) -> None:
    """Load a Meta ``.pth`` DINOv3 checkpoint into a ``timm`` model.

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
        if any(s in key for s in _META_DROPPED_SUBSTRINGS):
            dropped.append(key)
            continue
        mapped_key = _map_meta_key(key)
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


def load_hf_safetensors(model: nn.Module, weights_path: Path, device: torch.device) -> None:
    """Load a HuggingFace ``model.safetensors`` DINOv3 checkpoint into a ``timm`` model.

    The HuggingFace checkpoints store Q/K/V as separate projections (with zero
    Q/V biases); we concatenate them into ``timm``'s fused ``qkv.weight``.
    """
    from safetensors.torch import load_file

    state = load_file(weights_path)  # dict[str, Tensor] on CPU
    target = model.state_dict()

    mapped: dict[str, torch.Tensor] = {}
    qkv_parts: dict[str, dict[str, torch.Tensor]] = {}
    dropped = []
    for key, value in state.items():
        tk, part = _map_hf_key(key)
        if tk is None:
            dropped.append(key)
            continue
        if part in ("q", "k", "v"):
            qkv_parts.setdefault(tk, {})[part] = value
        else:
            if tk in target and target[tk].shape == value.shape:
                mapped[tk] = value
            else:
                dropped.append(key)

    for tk, parts in qkv_parts.items():
        if set(parts) != {"q", "k", "v"}:
            raise RuntimeError(f"Incomplete QKV weights for {tk}: {sorted(parts)}")
        mapped[tk] = torch.cat([parts["q"], parts["k"], parts["v"]], dim=0)

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing:
        raise RuntimeError(f"Missing backbone keys: {list(missing)[:10]}")
    if unexpected:
        raise RuntimeError(f"Unexpected backbone keys: {list(unexpected)[:10]}")
    if dropped:
        print(f"[backbone] dropped {len(dropped)} keys (unused/zero): {dropped[:6]} ...")


def load_weights(model: nn.Module, weights_path: Path, device: torch.device) -> None:
    """Load pretrained weights into a ``timm`` model, auto-detecting the format."""
    if str(weights_path).endswith(".safetensors"):
        load_hf_safetensors(model, weights_path, device)
    else:
        load_meta_checkpoint(model, weights_path, device)


# --- Factories -----------------------------------------------------------------

def build(weights_path: Path | None, device: torch.device, timm_model: str) -> Backbone:
    """Build a DINOv3 backbone and (optionally) load pretrained weights."""
    model = timm.create_model(timm_model, pretrained=False, num_classes=0).to(device)
    if weights_path is not None:
        load_weights(model, weights_path, device)
    model.eval()
    return Backbone(model, embed_dim=model.embed_dim, cls_index=0)


def make_build(timm_model: str):
    """Return a ``(weights_path, device) -> Backbone`` factory for ``timm_model``."""

    def factory(weights_path: Path | None, device: torch.device) -> Backbone:
        return build(weights_path, device, timm_model)

    factory.__name__ = f"build_{timm_model}"
    return factory
