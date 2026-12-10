"""
Training configuration for ArcFace fine-tuning.

Defines all hyperparameters, paths, and model architecture settings
used during fine-tuning of the w600k_r50 backbone.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Architecture configuration for the ArcFace backbone."""

    backbone: str = "r50"                    # ResNet50 backbone
    pretrained_weights: str = "w600k_r50"    # InsightFace pretrained checkpoint
    embedding_dim: int = 512                 # Output embedding dimensionality
    total_conv_layers: int = 49              # Total convolutional layers in ResNet50

    # Layer freezing strategy
    # ResNet50 structure: stem(1) + layer1(9) + layer2(12) + layer3(18) + layer4(9) = 49
    frozen_blocks: List[str] = field(
        default_factory=lambda: ["stem", "layer1", "layer2"]
    )
    unfrozen_blocks: List[str] = field(
        default_factory=lambda: ["layer3", "layer4"]
    )
    frozen_layers: int = 33                  # stem(1) + layer1(9) + layer2(12) + partial layer3
    unfrozen_layers: int = 16                # Remaining layer3 + layer4
    # The pretrained backbone is converted from InsightFace's ONNX file with onnx2torch,
    # so layers are unfrozen by position: the last `unfrozen_layers` conv layers plus
    # every parameter layer after the first of them (BN / PReLU / FC / BN head).
    onnx_path: str = "~/.insightface/models/buffalo_l/w600k_r50.onnx"

    # Dropout
    dropout_rate: float = 0.4


@dataclass
class ArcFaceConfig:
    """Configuration for the ArcFace classification head."""

    margin: float = 0.5          # Additive angular margin (m)
    scale: float = 64.0          # Feature scale (s)
    easy_margin: bool = False    # Whether to use easy margin variant


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 5e-4
    betas: Tuple[float, float] = (0.9, 0.999)

    # Scheduler
    scheduler: str = "cosine_annealing"
    t_max: int = 12              # CosineAnnealing T_max (= total epochs)
    eta_min: float = 1e-6        # Minimum learning rate

    # Training loop
    epochs: int = 12
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True

    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_metric: str = "val_accuracy"

    # Mixed precision
    use_amp: bool = True

    # Gradient clipping
    max_grad_norm: float = 1.0


@dataclass
class AugmentationConfig:
    """Data augmentation pipeline settings."""

    # RandAugment
    randaugment_n: int = 2       # Number of augmentation transforms
    randaugment_m: int = 9       # Magnitude of transforms

    # Standard augmentations
    horizontal_flip_prob: float = 0.5
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.1
    color_jitter_hue: float = 0.05

    # Input size
    input_size: Tuple[int, int] = (112, 112)  # ArcFace standard input

    # Normalization: ArcFace w600k_r50 was trained on (pixel - 127.5) / 127.5,
    # i.e. mean 0.5 / std 0.5 after ToTensor(). ImageNet stats would shift every input.
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass
class PathConfig:
    """File and directory paths."""

    data_dir: Path = Path("../data/crops")
    checkpoint_dir: Path = Path("./checkpoints")
    log_dir: Path = Path("./runs")
    export_dir: Path = Path("../ml/weights")

    # Train/val split
    val_split: float = 0.2

    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    """Master configuration combining all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    arcface: ArcFaceConfig = field(default_factory=ArcFaceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Device
    device: str = "cuda"
    seed: int = 42


def get_config(**overrides) -> Config:
    """Create a Config, optionally overriding defaults via kwargs."""
    config = Config()

    # Apply any CLI overrides
    for key, value in overrides.items():
        parts = key.split(".")
        obj = config
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)

    return config
