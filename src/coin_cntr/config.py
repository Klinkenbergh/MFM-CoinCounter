"""Configuration dataclasses for training / evaluating coin-classification models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

# Default dataset root for the single-coin crops.
DEFAULT_DATASET = Path("datasets/euro-coins-dataset/single_coin")
# Default DINOv3 pretrained checkpoint.
DEFAULT_DINOV3_WEIGHTS = Path(
    "models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
)


def trained_dir(model_name: str) -> Path:
    """Return the default output directory for a model: ``models/trained/<NAME>``."""
    return Path("models/trained") / model_name


@dataclass
class TrainConfig:
    """Hyper-parameters for a training run.

    ``weights`` points at the pretrained backbone weights. For frozen linear
    probing, head-only checkpoints are written by default and the backbone is
    re-loaded from ``weights`` on load; ``weights`` may be ``None`` only for
    random-initialized smoke tests or full (backbone-included) checkpoints.
    """

    dataset: Path = DEFAULT_DATASET
    weights: Path | None = DEFAULT_DINOV3_WEIGHTS
    img_size: int = 224
    batch_size: int = 16
    epochs: int = 1
    lr: float = 1e-3
    val_split: float = 0.2
    limit: int | None = None
    unfreeze_backbone: bool = False
    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        # Stringify paths so checkpoints can be loaded with weights_only=True.
        d["dataset"] = str(d["dataset"])
        if d["weights"] is not None:
            d["weights"] = str(d["weights"])
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        data = dict(data)
        data["dataset"] = Path(data["dataset"])
        if data.get("weights") is not None:
            data["weights"] = Path(data["weights"])
        return cls(**data)
