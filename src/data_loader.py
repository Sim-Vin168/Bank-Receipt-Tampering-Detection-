"""Load receipts with bank and real/edited labels."""

from collections import Counter, defaultdict
from collections.abc import Callable
import hashlib
from pathlib import Path
import random

from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BANK_SAMPLE = tuple[Path, str, str, str]
AUTHENTICITY_CLASSES = ("real", "edited")


def discover_receipts(
    real_dir: Path, edited_dir: Path
) -> tuple[list[BANK_SAMPLE], list[str]]:
    """Read ``<label>/<bank>/<image>`` trees and preserve matching filename groups."""
    roots = ((real_dir, "real"), (edited_dir, "edited"))
    samples: list[BANK_SAMPLE] = []
    for root, authenticity in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Receipt dataset directory not found: {root}")
        for bank_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            for image_path in sorted(bank_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    group_id = f"{bank_dir.name.casefold()}:{image_path.stem.casefold()}"
                    samples.append(
                        (image_path, bank_dir.name, authenticity, group_id)
                    )

    if not samples:
        raise ValueError(f"No supported receipt images found in {real_dir} or {edited_dir}.")

    bank_names = sorted({bank for _, bank, _, _ in samples})
    if len(bank_names) < 2:
        raise ValueError(
            f"Expected at least two bank folders across the datasets; found {bank_names}."
        )

    return samples, bank_names


def split_receipts(
    samples: list[BANK_SAMPLE], seed: int
) -> tuple[list[BANK_SAMPLE], list[BANK_SAMPLE], list[BANK_SAMPLE]]:
    """Split by receipt identity and image content to prevent duplicate leakage."""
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

    content_labels: dict[str, tuple[str, str]] = {}
    for sample in samples:
        image_path, bank, authenticity, group_id = sample
        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        label = (bank, authenticity)
        previous_label = content_labels.setdefault(image_hash, label)
        if previous_label != label:
            raise ValueError(
                "Identical image content appears with conflicting bank or "
                "authenticity labels."
            )
        union(group_id, f"sha256:{image_hash}")

    grouped: dict[str, list[BANK_SAMPLE]] = defaultdict(list)
    for sample in samples:
        grouped[find(sample[3])].append(sample)

    by_bank_and_edit_presence: dict[tuple[str, bool], list[list[BANK_SAMPLE]]] = (
        defaultdict(list)
    )
    for receipt_group in grouped.values():
        bank = receipt_group[0][1]
        contains_edit = any(sample[2] == "edited" for sample in receipt_group)
        by_bank_and_edit_presence[(bank, contains_edit)].append(receipt_group)

    rng = random.Random(seed)
    splits: list[list[BANK_SAMPLE]] = [[], [], []]
    for (bank, contains_edit), receipt_groups in sorted(
        by_bank_and_edit_presence.items()
    ):
        rng.shuffle(receipt_groups)
        group_count = len(receipt_groups)
        if group_count < 3:
            raise ValueError(
                f"Bank {bank!r} has only {group_count} independent receipt groups "
                f"with edited={contains_edit}; at least 3 are needed to put this "
                "group type into train, validation, and test without leakage."
            )

        validation_count = max(1, int(group_count * 0.1))
        test_count = max(1, int(group_count * 0.2))
        if validation_count + test_count >= group_count:
            raise ValueError(
                f"Not enough independent receipt groups for bank {bank!r} "
                f"with edited={contains_edit}."
            )

        validation_groups = receipt_groups[:validation_count]
        test_groups = receipt_groups[
            validation_count : validation_count + test_count
        ]
        train_groups = receipt_groups[validation_count + test_count :]
        for destination, receipt_groups_for_split in zip(
            splits, (train_groups, validation_groups, test_groups)
        ):
            for receipt_group in receipt_groups_for_split:
                destination.extend(receipt_group)

    return splits[0], splits[1], splits[2]


class ReceiptDataset(Dataset[tuple[Tensor, int, int]]):
    """An image dataset with bank and authenticity labels."""

    def __init__(
        self,
        samples: list[BANK_SAMPLE],
        bank_names: list[str],
        transform: Callable[[Image.Image], Tensor],
    ) -> None:
        self.samples = samples
        self.bank_to_idx = {
            name: index for index, name in enumerate(bank_names)
        }
        self.authenticity_to_idx = {
            name: index for index, name in enumerate(AUTHENTICITY_CLASSES)
        }
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        image_path, bank, authenticity, _ = self.samples[index]
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return (
            self.transform(image),
            self.bank_to_idx[bank],
            self.authenticity_to_idx[authenticity],
        )


def count_labels(samples: list[BANK_SAMPLE]) -> dict[str, Counter[str]]:
    """Count bank and authenticity labels for training diagnostics."""
    counts = {
        "bank": Counter(bank for _, bank, _, _ in samples),
        "authenticity": Counter(status for _, _, status, _ in samples),
    }
    return counts
