"""Conservative augmentations that preserve receipt text orientation."""

from torchvision import transforms


def training_augmentation() -> transforms.Compose:
    """Return mild rotation and lighting changes; never mirror receipt text."""
    return transforms.Compose(
        [
            transforms.RandomRotation(degrees=3, fill=255),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ]
    )
