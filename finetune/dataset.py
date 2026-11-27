"""
Face Crop Dataset for ArcFace fine-tuning.

Loads face crops organized by person identity from the data/crops directory.
Each subdirectory represents one identity class.

Directory structure expected:
    data/crops/
    ├── person_001/
    │   ├── crop_0001.jpg
    │   ├── crop_0002.jpg
    │   └── ...
    ├── person_002/
    │   └── ...
    └── ...
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from torchvision.transforms import RandAugment

from config import AugmentationConfig, Config


class FaceCropDataset(Dataset):
    """
    PyTorch Dataset for face crops organized by identity.

    Each person's directory is treated as a class label.
    Crops are loaded, resized to 112×112, and augmented for training.
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[T.Compose] = None,
        min_crops_per_identity: int = 2,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}

        self._build_index(min_crops_per_identity)

    def _build_index(self, min_crops: int):
        """Scan directory tree and build (path, label) pairs."""
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        person_dirs = sorted([
            d for d in self.root_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])

        label = 0
        for person_dir in person_dirs:
            crops = [
                f for f in person_dir.iterdir()
                if f.suffix.lower() in valid_extensions
            ]

            # Skip identities with too few samples
            if len(crops) < min_crops:
                continue

            self.class_to_idx[person_dir.name] = label
            self.idx_to_class[label] = person_dir.name

            for crop_path in sorted(crops):
                self.samples.append((crop_path, label))

            label += 1

        print(f"[Dataset] Found {len(self.samples)} crops across {label} identities")

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Load image
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label


def build_transforms(aug_config: AugmentationConfig, is_train: bool = True) -> T.Compose:
    """
    Build the augmentation pipeline.

    Training: RandAugment + HFlip + ColorJitter + Normalize
    Validation: Resize + Normalize only
    """
    if is_train:
        return T.Compose([
            T.Resize(aug_config.input_size),
            RandAugment(
                num_ops=aug_config.randaugment_n,
                magnitude=aug_config.randaugment_m,
            ),
            T.RandomHorizontalFlip(p=aug_config.horizontal_flip_prob),
            T.ColorJitter(
                brightness=aug_config.color_jitter_brightness,
                contrast=aug_config.color_jitter_contrast,
                saturation=aug_config.color_jitter_saturation,
                hue=aug_config.color_jitter_hue,
            ),
            T.ToTensor(),
            T.Normalize(mean=aug_config.mean, std=aug_config.std),
        ])
    else:
        return T.Compose([
            T.Resize(aug_config.input_size),
            T.ToTensor(),
            T.Normalize(mean=aug_config.mean, std=aug_config.std),
        ])


def create_dataloaders(
    config: Config,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create train and validation DataLoaders from the crop directory.

    Returns:
        train_loader, val_loader, num_classes
    """
    train_transform = build_transforms(config.augmentation, is_train=True)
    val_transform = build_transforms(config.augmentation, is_train=False)

    # Build full dataset with train transforms (we'll override for val split)
    full_dataset = FaceCropDataset(
        root_dir=str(config.paths.data_dir),
        transform=train_transform,
    )

    num_classes = full_dataset.num_classes

    # Train/val split
    total = len(full_dataset)
    val_size = int(total * config.paths.val_split)
    train_size = total - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )

    # Override val transforms
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
    )

    print(f"[DataLoader] Train: {train_size} samples | Val: {val_size} samples")
    print(f"[DataLoader] Classes: {num_classes} | Batch size: {config.training.batch_size}")

    return train_loader, val_loader, num_classes
