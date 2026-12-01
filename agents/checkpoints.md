# Checkpoints

Checkpoints are written by `src/coin_cntr/checkpoint.py`. They contain enough to
rebuild a model without re-reading all source files.

## Location

Trained models go to **`models/trained/<NAME>/`** by default (override with
`--out`). `NAME` is the model name (the CLI subcommand), e.g. `dino-single`.

- Default: one file per epoch — `epoch-<N>.pt`.
- With `--save-best`: a single `best.pt` that always holds the best-validation
  accuracy epoch (instead of one file per epoch).

## File format

A checkpoint is a `torch.save` dict:

```python
{
    "model_name": "dino-single",
    "config": {...},            # TrainConfig (stringified paths)
    "epoch": 10,
    "metrics": {"train_loss":..., "train_acc":..., "val_loss":..., "val_acc":...},
    "backbone_included": bool,  # False for head-only checkpoints
    "history": {...},           # per-epoch lists: train_loss/train_acc/val_loss/val_acc
    # one of the following, depending on backbone_included:
    "state_dict": {...},        # full backbone.* + head.* when backbone_included=True
    "head_state_dict": {...},   # only head.* when backbone_included=False
}
```

`history` records the per-epoch metrics for the whole run, so the learning curves
can be drawn when a checkpoint is loaded without re-training. With `--save-best`,
`best.pt` is written at the best-accuracy epoch but is patched with the **full**
run history after training finishes. (Older checkpoints may omit `history`.)

## Backbone inclusion

To keep frozen linear-probing checkpoints tiny, the **frozen backbone is excluded
by default** and re-loaded from the separate weights file (`config.weights`) on
load. Behavior:

| Scenario | `backbone_included` | Size |
|----------|---------------------|------|
| Frozen backbone (default) | `False` — head only | ~27 KB |
| `--save-frozen-backbone` | `True` — full state dict | ~342 MB |
| `--unfreeze-backbone` (fine-tune) | `True` — always saved | ~342 MB |

> A head-only checkpoint needs `config.weights` to be present to rebuild the
> backbone. If you move/delete the pretrained weights, head-only checkpoints can
> no longer be loaded.

## Loading

- `latest_checkpoint(out_dir)` returns `best.pt` if present, else the highest
  `epoch-<N>.pt`. This is what `eval` uses by default.
- `apply_checkpoint(model, ckpt)` loads the weights into an already-built model,
  handling both head-only and full checkpoints.

## CLI flags

- `--out DIR` — override the output/checkpoint directory.
- `--save-best` — write only `best.pt` (best val accuracy) instead of per-epoch.
- `--save-frozen-backbone` — include the frozen backbone in checkpoints.
- `--checkpoint PATH` (eval) — load a specific checkpoint instead of the default.
- `--resume` (train) — continue from the latest checkpoint in the output dir.
