"""Configuration dataclasses for training / evaluating coin-classification models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from coin_cntr.data.augment import AugmentationConfig
from coin_cntr.data.synthetic import SyntheticConfig

# Default dataset root: the raw multi-coin dataset. Single-coin crops are cut on
# the fly in memory (see ``coin_cntr.data.single_coin.SingleCoinDataset``); no
# cached ``single_coin`` directory is required.
DEFAULT_DATASET = Path("datasets/euro-coins-dataset")
# Default DINOv3 pretrained checkpoint (legacy Meta ``.pth``, backward compatible).
DEFAULT_DINOV3_WEIGHTS = Path(
    "models/dinov3_src/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
)

# Backbone name -> default pretrained weights (official HuggingFace safetensors).
DINOV3_WEIGHTS_BY_BACKBONE = {
    "dinov3-vits16": Path("models/dinov3_src/dinov3-vits16-pretrain-lvd1689m/model.safetensors"),
    "dinov3-vitb16": Path("models/dinov3_src/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"),
    "dinov3-vitl16": Path("models/dinov3_src/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"),
}


def trained_dir(model_name: str) -> Path:
    """Return the default output directory for a model: ``models/trained/<NAME>``."""
    return Path("models/trained") / model_name


def default_weights_for_backbone(backbone: str | None) -> Path | None:
    """Return the default pretrained weights for a backbone name.

    Unknown backbone names fall back to the legacy DINOv3-B ``.pth`` checkpoint.
    ``None`` (no explicit backbone) also falls back to the default checkpoint.
    """
    if backbone is None:
        return DEFAULT_DINOV3_WEIGHTS
    return DINOV3_WEIGHTS_BY_BACKBONE.get(backbone, DEFAULT_DINOV3_WEIGHTS)


def infer_backbone_from_weights(weights_path: Path | None) -> str | None:
    """Infer the backbone name from a weights path that names a DINOv3 variant.

    Useful when ``--weights`` points at a variant's safetensor directory but
    ``--backbone`` was not given (e.g. ``.../dinov3-vitl16.../model.safetensors``).
    Returns ``None`` when the path does not name a known variant.
    """
    if weights_path is None:
        return None
    s = str(weights_path)
    for name in DINOV3_WEIGHTS_BY_BACKBONE:
        if name in s:
            return name
    return None


@dataclass
class TrainConfig:
    """Hyper-parameters for a training run.

    ``weights`` points at the pretrained backbone weights. For frozen linear
    probing, head-only checkpoints are written by default and the backbone is
    re-loaded from ``weights`` on load; ``weights`` may be ``None`` only for
    random-initialized smoke tests or full (backbone-included) checkpoints.

    ``dataset`` may be a single directory or a list of directories; when several
    are given they are combined into one unified dataset. ``augment`` /
    ``synthetic`` configure the shared augmentation and on-the-fly synthetic
    images (``None`` disables them).
    """

    dataset: Path | list[Path] = DEFAULT_DATASET
    weights: Path | None = DEFAULT_DINOV3_WEIGHTS
    # Backbone variant name (key into the backbone registry). ``None`` means
    # "use the model's default backbone" (e.g. ``dinov3-vitb16``).
    backbone: str | None = None
    img_size: int = 224
    #: Upper cap for the per-batch resolution when ``dynamic_img_size`` is set.
    max_img_size: int = 512
    #: Sample a random input resolution per batch (in ``[img_size, max_img_size]``)
    #: during training instead of using a fixed ``img_size``. Validation/eval use
    #: ``max_img_size``.
    dynamic_img_size: bool = False
    #: Downscale source images whose longest side exceeds this (pixels) before
    #: cropping/augmenting; ``0`` disables. Keeps huge images (e.g. 4000x3000)
    #: from bottlenecking the CPU.
    max_source_size: int = 1000
    batch_size: int = 16
    epochs: int = 1
    lr: float = 1e-3
    val_split: float = 0.2
    test_split: float = 0.2
    limit: int | None = None
    unfreeze_backbone: bool = False
    seed: int = 0
    augment: AugmentationConfig | None = None
    synthetic: SyntheticConfig | None = None
    synthetic_prob: float = 0.0
    synthetic_ratio: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        # Stringify paths so checkpoints can be loaded with weights_only=True.
        if isinstance(d["dataset"], (list, tuple)):
            d["dataset"] = [str(p) for p in d["dataset"]]
        else:
            d["dataset"] = str(d["dataset"])
        if d["weights"] is not None:
            d["weights"] = str(d["weights"])
        if d.get("augment") is not None:
            d["augment"] = _augment_to_serializable(d["augment"])
        if d.get("synthetic") is not None:
            d["synthetic"] = _synthetic_to_serializable(d["synthetic"])
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        data = dict(data)
        dataset = data["dataset"]
        if isinstance(dataset, (list, tuple)):
            data["dataset"] = [Path(p) for p in dataset]
        else:
            data["dataset"] = Path(dataset)
        if data.get("weights") is not None:
            data["weights"] = Path(data["weights"])
        if data.get("augment") is not None:
            data["augment"] = _augment_from_dict(data["augment"])
        if data.get("synthetic") is not None:
            data["synthetic"] = _synthetic_from_dict(data["synthetic"])
        return cls(**data)


#: AugmentationConfig fields whose value is a (min, max) float pair.
_AUG_RANGES = ("brightness", "contrast", "saturation", "hue", "context_scale_range")


def _augment_from_dict(data: dict) -> AugmentationConfig:
    """Rebuild an :class:`AugmentationConfig` from a serialized dict."""
    data = dict(data)
    for key in _AUG_RANGES:
        if key in data and data[key] is not None:
            data[key] = tuple(float(v) for v in data[key])
    return AugmentationConfig(**data)


def _augment_to_serializable(data: dict) -> dict:
    """Normalize an :class:`AugmentationConfig` dict (from ``asdict``) for storage."""
    return dict(data)


def _synthetic_to_serializable(data: dict) -> dict:
    """Normalize a :class:`SyntheticConfig` dict (from ``asdict``) for storage.

    ``asdict`` leaves ``Path`` objects as-is; convert them to strings so the
    checkpoint stays JSON / ``weights_only`` friendly.
    """
    d = dict(data)
    d["backgrounds_dir"] = str(d["backgrounds_dir"])
    d["template_roots"] = [str(p) for p in d["template_roots"]]
    d["num_coins_range"] = tuple(int(v) for v in d["num_coins_range"])
    d["scale_range"] = tuple(float(v) for v in d["scale_range"])
    d["single_coin_fill"] = tuple(float(v) for v in d["single_coin_fill"])
    return d


def _synthetic_from_dict(data: dict) -> SyntheticConfig:
    """Rebuild a :class:`SyntheticConfig` from a serialized dict."""
    data = dict(data)
    data["backgrounds_dir"] = Path(data["backgrounds_dir"])
    data["template_roots"] = [Path(p) for p in data.get("template_roots", [])]
    data["num_coins_range"] = tuple(int(v) for v in data["num_coins_range"])
    data["scale_range"] = tuple(float(v) for v in data["scale_range"])
    data["single_coin_fill"] = tuple(float(v) for v in data.get("single_coin_fill", (0.30, 0.50)))
    return SyntheticConfig(**data)
