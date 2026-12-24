"""Dataset and model helpers for semantic receipt-field detection."""

import json
import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


FIELD_CLASSES = (
    "amount",
    "date_time",
    "recipient",
    "account_number",
    "reference_number",
)


def load_field_annotations(annotation_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load COCO-format boxes and resolve image paths relative to the JSON file."""
    with annotation_path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("Annotation file must contain a COCO JSON object.")

    categories = payload.get("categories")
    images = payload.get("images")
    annotations = payload.get("annotations")
    if not isinstance(categories, list) or not isinstance(images, list) or not isinstance(
        annotations, list
    ):
        raise ValueError("Annotation JSON must contain images, annotations, and categories.")

    category_names: dict[int, str] = {}
    for category in categories:
        if not isinstance(category, dict) or not isinstance(category.get("id"), int):
            raise ValueError("Each category must have an integer id and a name.")
        if category["id"] in category_names:
            raise ValueError(f"Duplicate category id: {category['id']}.")
        name = category.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each category must have a non-empty name.")
        category_names[category["id"]] = name
    if not category_names or len(set(category_names.values())) != len(category_names):
        raise ValueError("Category IDs and names must be non-empty and unique.")

    image_by_id: dict[int, dict[str, Any]] = {}
    for image in images:
        if (
            not isinstance(image, dict)
            or not isinstance(image.get("id"), int)
            or not isinstance(image.get("file_name"), str)
        ):
            raise ValueError("Each image must have an integer id and a file_name.")
        if image["id"] in image_by_id:
            raise ValueError(f"Duplicate image id: {image['id']}.")
        path = (annotation_path.parent / image["file_name"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Annotated image not found: {path}")
        with Image.open(path) as source:
            width, height = ImageOps.exif_transpose(source).size
        image_by_id[image["id"]] = {
            "id": image["id"],
            "path": path,
            "width": width,
            "height": height,
            "boxes": [],
            "labels": [],
        }

    category_labels = {
        category_id: index + 1
        for index, category_id in enumerate(category_names)
    }
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("Each annotation must be a JSON object.")
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        bbox = annotation.get("bbox")
        if image_id not in image_by_id:
            raise ValueError(f"Annotation refers to unknown image id: {image_id!r}.")
        if category_id not in category_names:
            raise ValueError(f"Annotation refers to unknown category id: {category_id!r}.")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(not isinstance(value, (int, float)) for value in bbox)
        ):
            raise ValueError("Each bbox must be [x, y, width, height] in pixels.")
        x, y, box_width, box_height = map(float, bbox)
        image = image_by_id[image_id]
        if (
            x < 0
            or y < 0
            or box_width <= 0
            or box_height <= 0
            or x + box_width > image["width"]
            or y + box_height > image["height"]
        ):
            raise ValueError(f"Invalid or out-of-image bbox for image id {image_id}.")
        image["boxes"].append([x, y, x + box_width, y + box_height])
        image["labels"].append(category_labels[category_id])

    return list(image_by_id.values()), list(category_names.values())


def split_field_images(
    images: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by receipt identity and content to avoid original/edited leakage."""
    parent: dict[str, str] = {}

    def find(group_id: str) -> str:
        parent.setdefault(group_id, group_id)
        if parent[group_id] != group_id:
            parent[group_id] = find(parent[group_id])
        return parent[group_id]

    def union(first: str, second: str) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    for image in images:
        path = image["path"]
        bank = path.parent.name.casefold()
        group_id = f"{bank}:{path.stem.casefold()}"
        image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        union(group_id, f"sha256:{image_hash}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for image in images:
        path = image["path"]
        group_id = f"{path.parent.name.casefold()}:{path.stem.casefold()}"
        grouped.setdefault(find(group_id), []).append(image)
    groups = list(grouped.values())
    if len(groups) < 3:
        raise ValueError("At least three independent receipt groups are needed to split data.")
    random.Random(seed).shuffle(groups)
    train_end = max(1, min(int(len(groups) * 0.7), len(groups) - 2))
    validation_end = max(
        train_end + 1, min(int(len(groups) * 0.85), len(groups) - 1)
    )
    train = [image for group in groups[:train_end] for image in group]
    validation = [image for group in groups[train_end:validation_end] for image in group]
    test = [image for group in groups[validation_end:] for image in group]
    return train, validation, test


class ReceiptFieldDataset(Dataset[tuple[Tensor, dict[str, Tensor]]]):
    """Load images and COCO boxes for Faster R-CNN."""

    def __init__(self, images: list[dict[str, Any]]) -> None:
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        record = self.images[index]
        with Image.open(record["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image_tensor = torch.from_numpy(np.array(image, copy=True))
            image_tensor = image_tensor.permute(2, 0, 1).float() / 255
        target = {
            "boxes": torch.tensor(record["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(record["labels"], dtype=torch.int64),
            "image_id": torch.tensor(record["id"], dtype=torch.int64),
        }
        return image_tensor, target


def build_field_detector(num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """Build a pretrained Faster R-CNN model for the supplied field classes."""
    if num_classes < 2:
        raise ValueError("At least one field class plus background is required.")
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    input_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(input_features, num_classes)
    return model
