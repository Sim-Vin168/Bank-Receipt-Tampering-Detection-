"""Image transforms for bank-layout model training and inference."""

from PIL import Image, ImageOps
from torchvision import transforms

from src.augmentation import training_augmentation


IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def _resize_with_padding(image: Image.Image) -> Image.Image:
    return ImageOps.pad(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(255, 255, 255),
    )


def build_transform(training: bool = False) -> transforms.Compose:
    """Resize without distorting receipt proportions, then normalize for EfficientNet."""
    steps = []
    if training:
        steps.append(training_augmentation())
    steps.extend(
        [
            transforms.Lambda(_resize_with_padding),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    return transforms.Compose(steps)
