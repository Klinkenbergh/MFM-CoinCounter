"""A uniform interface over pretrained vision backbones.

Different backbones (DINOv3, a future CNN, a different ViT, ...) expose
different APIs. To keep the rest of the codebase simple, every backbone is
wrapped in a :class:`Backbone` adapter that offers a single, consistent
interface:

* ``embed_dim``      — the dimension of the image representation,
* ``forward_features(x)`` — the full token sequence ``[B, N, D]``,
* ``embed(x)``       — the image representation ``[B, D]`` (by default the CLS
  token, but a subclass can override it, e.g. to mean-pool patch tokens).
"""

from __future__ import annotations

from torch import Tensor, nn


class Backbone(nn.Module):
    """Adapter exposing a uniform ``embed``/``forward_features`` interface.

    Parameters
    ----------
    model:
        The underlying model (e.g. a ``timm`` model). It must provide a
        ``forward_features(x) -> [B, N, D]`` method.
    embed_dim:
        Dimension ``D`` of the feature vectors.
    cls_index:
        Index of the token to use as the image representation. The CLS token is
        index ``0``; some backbones use a different index or no CLS token at all.
    """

    def __init__(self, model: nn.Module, embed_dim: int, cls_index: int = 0):
        super().__init__()
        self.model = model
        self.embed_dim = embed_dim
        self.cls_index = cls_index

    def forward_features(self, x: Tensor) -> Tensor:
        """Return the full token sequence ``[B, N, D]``."""
        return self.model.forward_features(x)

    def embed(self, x: Tensor) -> Tensor:
        """Return the image representation ``[B, D]`` (CLS token by default)."""
        return self.forward_features(x)[:, self.cls_index]

    def forward(self, x: Tensor) -> Tensor:
        return self.embed(x)
