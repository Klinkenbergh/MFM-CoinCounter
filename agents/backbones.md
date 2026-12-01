# Backbones

A **backbone** is the vision feature extractor. Each backbone is wrapped in a
`Backbone` adapter (in `src/coin_cntr/backbones/base.py`) that exposes a uniform
interface, so the rest of the code never depends on a specific model.

## The `Backbone` adapter

```python
class Backbone(nn.Module):
    embed_dim: int        # dimension of the image representation
    def forward_features(x):  # full token sequence [B, N, D]
    def embed(x):             # image representation [B, D] (CLS token by default)
    def forward(x):           # alias for embed(x)
```

Subclasses can override `embed` to change how the image representation is
produced (e.g. mean-pool patch tokens, or a detection-head feature map).

## Registry

Backbones are registered by short name in `src/coin_cntr/backbones/__init__.py`:

```python
register_backbone("dinov3-vitb16")(dinov3.build)
```

The factory signature is `(weights_path: Path | None, device) -> Backbone`.
`build_backbone(name, weights_path, device)` looks it up.

## Current backbones

### `dinov3-vitb16`

DINOv3 ViT-B/16, provided by `timm` (`timm.create_model("vit_base_patch16_dinov3")`,
DINOv3 support since timm v1.0.20). Defined in `backbones/dinov3.py`.

- Loads the Meta checkpoint
  `models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` into the timm
  model via a small key mapping (`storage_tokens → reg_token`,
  `blocks.N.ls1.gamma → gamma_1`, `blocks.N.ls2.gamma → gamma_2`).
- Dropped keys (unused/zero/recomputed): `mask_token`, `rope_embed.periods`,
  `attn.qkv.bias`/`bias_mask` (the non-`qkvb` timm variant is used because the
  original QKV biases are all zero).
- `forward_features` returns `[B, 1 + 4 + HW, 768]`; the CLS token is index `0`
  (used as `embed`).

## Adding a new backbone

1. Create a module (e.g. `backbones/mybackbone.py`) with a `build(weights_path, device) -> Backbone`
   factory.
2. Register it: `register_backbone("my-backbone")(mybackbone.build)` in
   `backbones/__init__.py`.
3. Reference the key from a `ModelSpec` (see `models.md`).

If the backbone needs a different image representation or head, subclass
`Backbone` (override `embed`) and/or `CoinClassifier`.
