"""Evaluation helpers for the multi-task receipt classifier."""

import csv
import json
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from config import CONFUSION_MATRIX_DIR, METRICS_DIR


def _task_metrics(
    targets: list[int], predictions: list[int], class_names: list[str]
) -> dict[str, Any]:
    label_ids = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "sample_count": len(targets),
        "class_names": class_names,
        "classification_report": classification_report(
            targets,
            predictions,
            labels=label_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=label_ids
        ).tolist(),
    }


def _save_confusion_matrix(
    matrix: list[list[int]], class_names: list[str], output_path: Path
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *class_names])
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name, *row])


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    bank_names: list[str],
    authenticity_names: list[str],
    device: torch.device,
    metrics_dir: Path = METRICS_DIR,
    confusion_matrix_dir: Path = CONFUSION_MATRIX_DIR,
) -> dict[str, dict[str, Any]]:
    """Evaluate bank and edit-status predictions and save their metrics."""
    model.eval()
    bank_targets: list[int] = []
    bank_predictions: list[int] = []
    authenticity_targets: list[int] = []
    authenticity_predictions: list[int] = []

    with torch.inference_mode():
        for images, bank_labels, authenticity_labels in data_loader:
            bank_logits, authenticity_logits = model(images.to(device))
            bank_predictions.extend(bank_logits.argmax(dim=1).cpu().tolist())
            authenticity_predictions.extend(
                authenticity_logits.argmax(dim=1).cpu().tolist()
            )
            bank_targets.extend(bank_labels.tolist())
            authenticity_targets.extend(authenticity_labels.tolist())

    if not bank_targets:
        raise ValueError("Cannot evaluate the model on an empty dataset.")
    metrics = {
        "bank": _task_metrics(bank_targets, bank_predictions, bank_names),
        "authenticity": _task_metrics(
            authenticity_targets, authenticity_predictions, authenticity_names
        ),
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    confusion_matrix_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "receipt_model_test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)
    _save_confusion_matrix(
        metrics["bank"]["confusion_matrix"],
        bank_names,
        confusion_matrix_dir / "bank_layout_test_confusion_matrix.csv",
    )
    _save_confusion_matrix(
        metrics["authenticity"]["confusion_matrix"],
        authenticity_names,
        confusion_matrix_dir / "edit_status_test_confusion_matrix.csv",
    )
    return metrics
