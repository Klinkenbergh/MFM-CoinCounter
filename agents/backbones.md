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
register_backbone("dinov3-vitb16")(dinov3.make_build("vit_base_patch16_dinov3"))
```

The factory signature is `(weights_path: Path | None, device) -> Backbone`.
`build_backbone(name, weights_path, device)` looks it up.

## Current backbones

DINOv3 is provided by `timm` (`timm.create_model("vit_*_patch16_dinov3")`,
DINOv3 support since timm v1.0.20). Three sizes are registered in
`backbones/dinov3.py` (see `DINOV3_MODELS`):

| Backbone name   | timm model                | embed dim |
|-----------------|---------------------------|-----------|
| `dinov3-vits16` | `vit_small_patch16_dinov3`| 384       |
| `dinov3-vitb16` | `vit_base_patch16_dinov3` | 768       |
| `dinov3-vitl16` | `vit_large_patch16_dinov3`| 1024      |

All three use the non-`qkvb` timm variant (the original QKV biases are zero).

### Weight formats

`build` auto-detects the checkpoint format from the file extension:

- **HuggingFace `safetensors`** (the official DINOv3 release, `DINOv3ViTModel`):
  a directory with `model.safetensors` + `config.json`. The HF keys are mapped
  onto the timm model:
  * `embeddings.cls_token → cls_token`, `embeddings.register_tokens → reg_token`,
    `embeddings.patch_embeddings.{weight,bias} → patch_embed.proj.{weight,bias}`.
  * `layer.N.attention.{q,k,v}_proj.weight` are concatenated into
    `blocks.N.attn.qkv.weight`; `o_proj.{weight,bias} → attn.proj.{weight,bias}`.
  * `layer.N.layer_scale{1,2}.lambda1 → blocks.N.gamma_{1,2}`,
    `mlp.{up,down}_proj → mlp.{fc1,fc2}` and the norms map 1:1.
  * Dropped (unused/zero): `embeddings.mask_token` and the Q/V/K projection
    biases (the HF Q/V biases are all zero, so the non-`qkvb` timm variant is used).
- **Meta `.pth`** (the original DINOv3 release) for backward compatibility, via a
  small key mapping (`storage_tokens → reg_token`,
  `blocks.N.ls1.gamma → gamma_1`, `blocks.N.ls2.gamma → gamma_2`) and the same
  dropped keys.

- `forward_features` returns `[B, 1 + 4 + HW, D]`; the CLS token is index `0`
  (used as `embed`), and `embed_dim` is `D` (384/768/1024).

## Adding a new backbone

1. Create a module (e.g. `backbones/mybackbone.py`) with a `build(weights_path, device) -> Backbone`
   factory.
2. Register it: `register_backbone("my-backbone")(mybackbone.build)` in
   `backbones/__init__.py`.
3. Reference the key from a `ModelSpec` (see `models.md`).

If the backbone needs a different image representation or head, subclass
`Backbone` (override `embed`) and/or `CoinClassifier`.
