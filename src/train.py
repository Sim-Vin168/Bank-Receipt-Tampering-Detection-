"""Train the multi-task EfficientNet-B0 receipt classifier."""

from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    RECEIPT_MODEL_PATH,
    RANDOM_SEED,
    REAL_RECEIPTS_DIR,
    EDITED_RECEIPTS_DIR,
)
from src.data_loader import (
    AUTHENTICITY_CLASSES,
    ReceiptDataset,
    count_labels,
    discover_receipts,
    split_receipts,
)
from src.evaluate import evaluate_model
from src.model import ReceiptClassifier, build_model
from src.preprocessing import build_transform


EPOCHS = 20
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
PATIENCE = 5


def _class_weights(
    counts: Counter[str], class_names: list[str], device: torch.device
) -> torch.Tensor:
    missing = [name for name in class_names if counts[name] == 0]
    if missing:
        raise ValueError(f"Training split is missing classes: {', '.join(missing)}.")
    total = sum(counts.values())
    return torch.tensor(
        [total / (len(class_names) * counts[name]) for name in class_names],
        dtype=torch.float32,
        device=device,
    )


def _run_epoch(
    model: ReceiptClassifier,
    data_loader: DataLoader,
    bank_criterion: nn.Module,
    authenticity_criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.eval()
    model.bank_head.train(training)
    model.authenticity_head.train(training)
    total_loss = 0.0
    total_bank_loss = 0.0
    total_authenticity_loss = 0.0
    sample_count = 0

    for images, bank_labels, authenticity_labels in data_loader:
        images = images.to(device)
        bank_labels = bank_labels.to(device)
        authenticity_labels = authenticity_labels.to(device)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            bank_logits, authenticity_logits = model(images)
            bank_loss = bank_criterion(bank_logits, bank_labels)
            authenticity_loss = authenticity_criterion(
                authenticity_logits, authenticity_labels
            )
            loss = bank_loss + authenticity_loss
            if training:
                loss.backward()
                optimizer.step()

        batch_size = bank_labels.size(0)
        total_loss += loss.item() * batch_size
        total_bank_loss += bank_loss.item() * batch_size
        total_authenticity_loss += authenticity_loss.item() * batch_size
        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("A training or validation split is empty.")
    return (
        total_loss / sample_count,
        total_bank_loss / sample_count,
        total_authenticity_loss / sample_count,
    )


def main() -> None:
    """Train, save, and evaluate bank and real/edited predictions."""
    torch.manual_seed(RANDOM_SEED)
    samples, bank_names = discover_receipts(REAL_RECEIPTS_DIR, EDITED_RECEIPTS_DIR)
    train_samples, validation_samples, test_samples = split_receipts(
        samples, RANDOM_SEED
    )

    print(f"Bank classes: {', '.join(bank_names)}")
    print(f"Authenticity labels: {', '.join(AUTHENTICITY_CLASSES)}")
    for split_name, split_samples in (
        ("train", train_samples),
        ("validation", validation_samples),
        ("test", test_samples),
    ):
        counts = count_labels(split_samples)
        print(
            f"{split_name}: {len(split_samples)} images; "
            f"banks={dict(counts['bank'])}; "
            f"labels={dict(counts['authenticity'])}"
        )
    if len(samples) < 400:
        print(
            "WARNING: fewer than 400 labeled images are available. "
            "Edit-status predictions are experimental and may learn bank or "
            "editing-workflow shortcuts instead of general manipulation cues."
        )

    train_dataset = ReceiptDataset(
        train_samples, bank_names, transform=build_transform(training=True)
    )
    validation_dataset = ReceiptDataset(
        validation_samples, bank_names, transform=build_transform()
    )
    test_dataset = ReceiptDataset(
        test_samples, bank_names, transform=build_transform()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    train_counts = count_labels(train_samples)
    model = build_model(num_banks=len(bank_names), pretrained=True).to(device)
    bank_criterion = nn.CrossEntropyLoss(
        weight=_class_weights(train_counts["bank"], bank_names, device)
    )
    authenticity_criterion = nn.CrossEntropyLoss(
        weight=_class_weights(
            train_counts["authenticity"], list(AUTHENTICITY_CLASSES), device
        )
    )
    optimizer = torch.optim.AdamW(
        [
            *model.bank_head.parameters(),
            *model.authenticity_head.parameters(),
        ],
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_bank_loss, train_edit_loss = _run_epoch(
            model,
            train_loader,
            bank_criterion,
            authenticity_criterion,
            device,
            optimizer=optimizer,
        )
        validation_loss, validation_bank_loss, validation_edit_loss = _run_epoch(
            model,
            validation_loader,
            bank_criterion,
            authenticity_criterion,
            device,
        )
        print(
            f"Epoch {epoch:02d}/{EPOCHS} - "
            f"train loss={train_loss:.4f} "
            f"(bank={train_bank_loss:.4f}, edit={train_edit_loss:.4f}); "
            f"validation loss={validation_loss:.4f} "
            f"(bank={validation_bank_loss:.4f}, edit={validation_edit_loss:.4f})"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: validation loss did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    RECEIPT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "bank_classes": bank_names,
            "authenticity_classes": list(AUTHENTICITY_CLASSES),
            "architecture": "efficientnet_b0_multitask",
        },
        RECEIPT_MODEL_PATH,
    )
    print(f"Saved model: {RECEIPT_MODEL_PATH}")

    metrics = evaluate_model(
        model, test_loader, bank_names, list(AUTHENTICITY_CLASSES), device
    )
    print(
        "Test accuracy: "
        f"bank={metrics['bank']['accuracy']:.3f}, "
        f"edit-status={metrics['authenticity']['accuracy']:.3f}"
    )
    print(
        "Test scores are not reliable evidence of real-world authenticity "
        "detection. Verify transactions against trusted bank records."
    )


if __name__ == "__main__":
    main()
