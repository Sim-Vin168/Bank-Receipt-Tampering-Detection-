"""Train and evaluate a semantic receipt-field detector."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from config import METRICS_DIR
from src.field_detection import (
    ReceiptFieldDataset,
    build_field_detector,
    load_field_annotations,
    split_field_images,
)


def _collate_batch(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def _box_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    top_left = torch.maximum(first[:2], second[:2])
    bottom_right = torch.minimum(first[2:], second[2:])
    intersection_size = (bottom_right - top_left).clamp(min=0)
    intersection = intersection_size[0] * intersection_size[1]
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection).clamp(min=1e-8)


def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    class_names: list[str],
    score_threshold: float,
) -> dict[str, Any]:
    model.eval()
    counts = {
        name: {"true_positive": 0, "false_positive": 0, "false_negative": 0}
        for name in class_names
    }
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            for prediction, target in zip(predictions, targets):
                matched: set[int] = set()
                selected = prediction["scores"] >= score_threshold
                pred_boxes = prediction["boxes"][selected].cpu()
                pred_labels = prediction["labels"][selected].cpu()
                for box, label in zip(pred_boxes, pred_labels):
                    class_name = class_names[int(label) - 1]
                    candidates = [
                        (index, _box_iou(box, gt_box))
                        for index, (gt_box, gt_label) in enumerate(
                            zip(target["boxes"], target["labels"])
                        )
                        if int(gt_label) == int(label) and index not in matched
                    ]
                    best = max(candidates, key=lambda item: float(item[1]), default=None)
                    if best is not None and best[1] >= 0.5:
                        matched.add(best[0])
                        counts[class_name]["true_positive"] += 1
                    else:
                        counts[class_name]["false_positive"] += 1
                for index, label in enumerate(target["labels"]):
                    if index not in matched:
                        counts[class_names[int(label) - 1]]["false_negative"] += 1

    total = {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    for values in counts.values():
        for key in total:
            total[key] += values[key]

    def scores(values: dict[str, int]) -> dict[str, float]:
        precision = values["true_positive"] / max(
            values["true_positive"] + values["false_positive"], 1
        )
        recall = values["true_positive"] / max(
            values["true_positive"] + values["false_negative"], 1
        )
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-8),
        }

    return {
        "iou_threshold": 0.5,
        "score_threshold": score_threshold,
        "overall": scores(total),
        "per_field": {name: scores(values) for name, values in counts.items()},
        "counts": counts,
    }


def train(
    annotation_path: Path,
    output_path: Path,
    epochs: int = 15,
    batch_size: int = 2,
    score_threshold: float = 0.5,
) -> None:
    images, class_names = load_field_annotations(annotation_path)
    train_images, validation_images, test_images = split_field_images(images)
    print(
        f"Images: train={len(train_images)}, validation={len(validation_images)}, "
        f"test={len(test_images)}; fields={class_names}"
    )
    train_loader = DataLoader(
        ReceiptFieldDataset(train_images),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_batch,
    )
    validation_loader = DataLoader(
        ReceiptFieldDataset(validation_images),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_batch,
    )
    test_loader = DataLoader(
        ReceiptFieldDataset(test_images),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_batch,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
    model = build_field_detector(num_classes=len(class_names) + 1).to(device)
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )

    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_images, targets in train_loader:
            loss_items = model(
                [image.to(device) for image in batch_images],
                [
                    {key: value.to(device) for key, value in target.items()}
                    for target in targets
                ],
            )
            loss = sum(loss_items.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss)

        validation = _evaluate(
            model, validation_loader, device, class_names, score_threshold
        )
        validation_f1 = validation["overall"]["f1"]
        print(
            f"Epoch {epoch:02d}/{epochs} - "
            f"train loss={total_loss / max(len(train_loader), 1):.4f}; "
            f"validation precision={validation['overall']['precision']:.3f}, "
            f"recall={validation['overall']['recall']:.3f}, "
            f"F1={validation_f1:.3f}"
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a field-detector checkpoint.")
    model.load_state_dict(best_state)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "field_classes": class_names,
            "architecture": "fasterrcnn_resnet50_fpn",
        },
        output_path,
    )
    test_metrics = _evaluate(model, test_loader, device, class_names, score_threshold)
    metrics_path = METRICS_DIR / "field_detector_test_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved detector: {output_path}")
    print(f"Saved held-out test metrics: {metrics_path}")
    print(f"Test metrics: {json.dumps(test_metrics['overall'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("annotations/receipt_fields.json"),
        help="COCO JSON annotations with image paths relative to that JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/final/receipt_field_detector.pth"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    if not 0 < args.score_threshold < 1:
        parser.error("--score-threshold must be between 0 and 1.")
    train(
        args.annotations,
        args.output,
        args.epochs,
        args.batch_size,
        args.score_threshold,
    )


if __name__ == "__main__":
    main()
