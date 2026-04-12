"""
TextureDataset — PyTorch Dataset for loading, augmenting, and serving
texture patches for training / validation / testing.
"""

import os
import glob
import random

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from training.config import (
    IMAGE_SIZE,
    CHANNELS,
    TRAIN_RATIO,
    VAL_RATIO,
    AUGMENT_FLIP_P,
    AUGMENT_BRIGHTNESS,
    AUGMENT_CONTRAST,
    DATA_PROCESSED_DIR,
)


class TextureDataset(Dataset):
    """
    Loads RGB texture patches from a flat directory of images.

    Parameters
    ----------
    root_dir : str
        Directory containing .png / .jpg / .jpeg images.
    image_size : int
        Target spatial resolution (square). Default from config.
    augment : bool
        Whether to apply random augmentation (train only).
    """

    EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    def __init__(
        self,
        root_dir: str = DATA_PROCESSED_DIR,
        image_size: int = IMAGE_SIZE,
        augment: bool = False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.image_size = image_size
        self.augment = augment

        # Gather image paths
        self.image_paths: list[str] = sorted(
            p
            for p in glob.glob(os.path.join(root_dir, "**", "*"), recursive=True)
            if os.path.splitext(p)[1].lower() in self.EXTENSIONS
        )

        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"No images found in {root_dir}. "
                "Make sure to place texture images in data/processed/."
            )

        # Build transforms
        tfms: list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # → [0, 1] float32, C×H×W
        ]
        if augment:
            tfms = [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=AUGMENT_FLIP_P),
                transforms.RandomVerticalFlip(p=AUGMENT_FLIP_P),
                transforms.RandomApply(
                    [transforms.RandomRotation(degrees=(90, 90))], p=0.5
                ),
                transforms.ColorJitter(
                    brightness=AUGMENT_BRIGHTNESS,
                    contrast=AUGMENT_CONTRAST,
                ),
                transforms.ToTensor(),
            ]
        self.transform = transforms.Compose(tfms)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


def get_dataloaders(
    root_dir: str = DATA_PROCESSED_DIR,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Returns train, val, and test DataLoaders with an 80/10/10 split.

    All three splits use the *same* underlying image list; only the
    training split applies augmentation.
    """

    full_dataset = TextureDataset(root_dir, image_size, augment=False)
    n = len(full_dataset)

    # Deterministic split
    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    # Train dataset *with* augmentation
    train_dataset = TextureDataset(root_dir, image_size, augment=True)

    train_loader = DataLoader(
        Subset(train_dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        Subset(full_dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        Subset(full_dataset, test_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
