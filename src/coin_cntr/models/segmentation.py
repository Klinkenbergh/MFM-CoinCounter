"""The ``dino-seg`` model: patch-level segmentation on top of a frozen DINOv3.

DINOv3 (a ViT) emits one token per image patch. Instead of the single CLS token
used by :class:`~coin_cntr.models.base.CoinClassifier`, this model takes the
*patch* tokens, reshapes them back into a spatial ``[D, grid, grid]`` feature map
and classifies every patch independently with a small per-patch MLP head
(implemented as 1x1 convolutions, so the backbone is left untouched).

The output has ``num_classes + 1`` channels: index ``0`` is background and
``1..num_classes`` are the coin denominations (in :data:`CLASS_NAMES` order).
This is patch-level semantic segmentation; the target is a ``[grid, grid]``
integer label map produced by
:class:`~coin_cntr.data.transforms.SegmentationTransform`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from coin_cntr.backbones import build_backbone
from coin_cntr.config import TrainConfig
from coin_cntr.data.transforms import DINOV3_PATCH_SIZE
from coin_cntr.models.base import ModelSpec, register_model

#: Backbone key used by this model.
_BACKBONE = "dinov3-vitb16"


class DinoSegmentation(nn.Module):
    """Patch-level segmentation head on top of a (frozen) DINOv3 backbone.

    Parameters
    ----------
    backbone:
        A :class:`~coin_cntr.backbones.base.Backbone` adapter.
    num_classes:
        Number of coin denominations. The head outputs ``num_classes + 1``
        channels (``0`` = background).
    img_size:
        Input resolution (width == height).
    patch_size:
        Backbone patch size (``16`` for DINOv3 ViT-B/16).
    freeze:
        Freeze the backbone parameters (only the head is trained).
    """

    task = "segmentation"

    def __init__(
        self,
        backbone,
        num_classes: int = 8,
        img_size: int = 224,
        patch_size: int = DINOV3_PATCH_SIZE,
        freeze: bool = True,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
            )
        self.backbone = backbone
        self.backbone_frozen = freeze
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.grid = img_size // patch_size

        self.head = nn.Sequential(
            nn.Conv2d(backbone.embed_dim, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes + 1, kernel_size=1),
        )
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-patch logits ``[B, num_classes + 1, grid, grid]``.

        The grid is derived from the input's spatial size, so the model accepts
        any resolution that is a multiple of ``patch_size`` (used by the dynamic
        per-batch sizing during training). The backbone (DINOv3) interpolates its
        positional embeddings, so no re-embedding is needed.
        """
        if self.backbone_frozen:
            with torch.no_grad():
                feats = self.backbone.forward_features(x)  # [B, N, D]
        else:
            feats = self.backbone.forward_features(x)

        # Patch tokens are the trailing ``grid*grid`` tokens (the CLS + register
        # tokens come first). Derive the grid from the (square) input.
        grid = x.shape[-1] // self.patch_size
        patch_tokens = feats[:, -grid * grid :, :]  # [B, grid*grid, D]
        b = patch_tokens.size(0)
        feat_map = patch_tokens.permute(0, 2, 1).reshape(b, self.backbone.embed_dim, grid, grid)
        return self.head(feat_map)


def _build(config: TrainConfig, device: torch.device) -> DinoSegmentation:
    """Build the segmentation model from a :class:`TrainConfig`."""
    backbone = build_backbone(_BACKBONE, config.weights, device)
    model = DinoSegmentation(
        backbone,
        num_classes=8,
        img_size=config.img_size,
        patch_size=DINOV3_PATCH_SIZE,
        freeze=not config.unfreeze_backbone,
    )
    if config.unfreeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad_(True)
    return model


register_model(
    ModelSpec(
        name="dino-seg",
        description="Per-patch (patch-level) coin segmentation on top of a frozen DINOv3 ViT-B/16.",
        backbone=_BACKBONE,
        num_classes=8,
        task="segmentation",
        build=_build,
    )
)
