"""Phase 1 dataset cleaning, validation, categorization, and manifest builder.

Safely quarantines exact duplicates and benchmark-leakage images (never deletes
originals), validates image readability and label consistency, detects shortcut
risks (resolution/format imbalances), and writes a reproducible manifest and
JSON report.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
from typing import Any

from PIL import Image, ImageOps

from config import (
    DATASET_DIR,
    EDITED_RECEIPTS_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    REAL_RECEIPTS_DIR,
)
from src.data_loader import IMAGE_EXTENSIONS, discover_receipts, split_receipts


QUARANTINE_DIRNAME = "_quarantine"
AC_STAGING_DIRNAME = "AC Transaction"
BENCHMARK_DIRNAME = "Testing Transaction"
BOXES_DIRNAME = "boxes"
MANIFEST_COLUMNS = [
    "rel_path",
    "filename",
    "source_folder",
    "role",
    "bank",
    "label",
    "edit_type",
    "receipt_group_id",
    "is_paired",
    "assigned_split",
    "sha256",
    "extension",
    "width",
    "height",
    "aspect_ratio",
    "file_size_bytes",
    "resolution_tier",
    "notes",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inspect_image(path: Path) -> dict[str, Any]:
    with Image.open(path) as img:
        transposed = ImageOps.exif_transpose(img)
        width, height = transposed.size
        mode = transposed.mode
        fmt = img.format
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions for {path}: {width}x{height}")
    max_dim = max(width, height)
    if max_dim <= 1400:
        tier = "standard_<=1400px"
    elif max_dim <= 1900:
        tier = "medium_1401-1900px"
    else:
        tier = "high_>1900px"
    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 4),
        "mode": mode,
        "format": fmt,
        "file_size_bytes": path.stat().st_size,
        "extension": path.suffix.lower(),
        "resolution_tier": tier,
    }


def _parse_benchmark_metadata(filename: str) -> tuple[str, str, str]:
    stem = Path(filename).stem
    lower_stem = stem.casefold()
    prefix = lower_stem.split("_")[0]
    bank = prefix.upper() if prefix in {"aba", "acleda", "wing"} else "UNKNOWN"
    if "_real" in lower_stem:
        return bank, "real", "none"
    if "_edit" in lower_stem:
        after_edit = lower_stem.split("_edit", 1)[1].lstrip("_ ").strip()
        edit_type = after_edit.replace(" ", "_") if after_edit else "unknown"
        return bank, "edited", edit_type
    return bank, "unknown", "unknown"


def _parse_boxes_bank(filename: str) -> str:
    prefix = Path(filename).stem.casefold().split("_")[0]
    if prefix in {"aba", "acleda", "wing"}:
        return prefix.upper()
    return "UNKNOWN"


def _choose_canonical_path(
    paths: list[Path], paired_stems: set[str]
) -> Path:
    """Keep the paired stem (e.g., aba_001.jpg) over generic photo_* copies."""
    return min(
        paths,
        key=lambda path: (
            0 if path.stem.casefold() in paired_stems else 1,
            len(path.name),
            path.name.casefold(),
        ),
    )


def _move_to_quarantine(
    source: Path, dataset_dir: Path, category: str, apply: bool
) -> Path:
    rel = source.relative_to(dataset_dir)
    destination = dataset_dir / QUARANTINE_DIRNAME / category / rel
    if apply:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(
                f"Quarantine destination already exists: {destination}"
            )
        shutil.move(str(source), str(destination))
    return destination


def _build_shortcut_warnings(
    labeled_rows: list[dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []

    heights_by_bank_label: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row in labeled_rows:
        heights_by_bank_label[(row["bank"], row["label"])].append(int(row["height"]))
    for bank in sorted({row["bank"] for row in labeled_rows}):
        real_heights = heights_by_bank_label[(bank, "real")]
        edited_heights = heights_by_bank_label[(bank, "edited")]
        if real_heights and edited_heights:
            real_median = statistics.median(real_heights)
            edited_median = statistics.median(edited_heights)
            ratio = max(real_median, edited_median) / max(
                min(real_median, edited_median), 1.0
            )
            if ratio >= 1.3:
                warnings.append(
                    {
                        "type": "resolution_imbalance",
                        "scope": f"training_pool/{bank}",
                        "real_median_height": real_median,
                        "edited_median_height": edited_median,
                        "ratio": round(ratio, 2),
                        "message": (
                            f"{bank} real vs. edited images differ in median height "
                            f"by {ratio:.2f}x ({real_median:.0f}px vs "
                            f"{edited_median:.0f}px). Normalize resolution and JPEG "
                            "quality before training to avoid editing-tool shortcuts."
                        ),
                    }
                )

    bench_exts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in benchmark_rows:
        bench_exts[(row["bank"], row["label"])][row["extension"]] += 1
    for bank in sorted({row["bank"] for row in benchmark_rows}):
        real_exts = set(bench_exts[(bank, "real")])
        edited_exts = set(bench_exts[(bank, "edited")])
        if real_exts and edited_exts and real_exts != edited_exts:
            warnings.append(
                {
                    "type": "format_imbalance",
                    "scope": f"unseen_benchmark/{bank}",
                    "real_extensions": dict(bench_exts[(bank, "real")]),
                    "edited_extensions": dict(bench_exts[(bank, "edited")]),
                    "message": (
                        f"Benchmark {bank} uses different file formats for real "
                        f"({dict(bench_exts[(bank, 'real')])}) vs. edited "
                        f"({dict(bench_exts[(bank, 'edited')])}). Convert copies to "
                        "matching JPEG format before final evaluation."
                    ),
                }
            )
    return warnings


def clean_dataset(
    dataset_dir: Path = DATASET_DIR,
    metrics_dir: Path = METRICS_DIR,
    apply: bool = False,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Validate, deduplicate (reversibly), check leakage, and write manifest."""
    real_dir = dataset_dir / REAL_RECEIPTS_DIR.name
    edited_dir = dataset_dir / EDITED_RECEIPTS_DIR.name
    staging_dir = dataset_dir / AC_STAGING_DIRNAME
    benchmark_dir = dataset_dir / BENCHMARK_DIRNAME
    boxes_dir = dataset_dir / BOXES_DIRNAME

    corrupt_files: list[dict[str, str]] = []
    unsupported_files: list[str] = []
    quarantine_actions: list[dict[str, str]] = []
    manifest_rows: list[dict[str, Any]] = []

    def inspect_safe(path: Path) -> dict[str, Any] | None:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            unsupported_files.append(path.relative_to(dataset_dir).as_posix())
            return None
        try:
            return _inspect_image(path)
        except Exception as error:
            corrupt_files.append(
                {
                    "path": path.relative_to(dataset_dir).as_posix(),
                    "error": str(error),
                }
            )
            return None

    # 1. Inspect frozen unseen benchmark (read-only).
    benchmark_hashes: dict[str, list[str]] = defaultdict(list)
    benchmark_rows: list[dict[str, Any]] = []
    if benchmark_dir.is_dir():
        for path in sorted(p for p in benchmark_dir.rglob("*") if p.is_file()):
            info = inspect_safe(path)
            if info is None:
                continue
            sha = _sha256(path)
            rel_path = path.relative_to(dataset_dir).as_posix()
            bank, label, edit_type = _parse_benchmark_metadata(path.name)
            benchmark_hashes[sha].append(rel_path)
            stem_group = (
                f"{bank.casefold()}:{'_'.join(path.stem.casefold().split('_')[:2])}"
            )
            row = {
                "rel_path": rel_path,
                "filename": path.name,
                "source_folder": BENCHMARK_DIRNAME,
                "role": "unseen_benchmark",
                "bank": bank,
                "label": label,
                "edit_type": edit_type,
                "receipt_group_id": stem_group,
                "is_paired": True,
                "assigned_split": "benchmark_unseen",
                "sha256": sha,
                "extension": info["extension"],
                "width": info["width"],
                "height": info["height"],
                "aspect_ratio": info["aspect_ratio"],
                "file_size_bytes": info["file_size_bytes"],
                "resolution_tier": info["resolution_tier"],
                "notes": "frozen_read_only_benchmark",
            }
            benchmark_rows.append(row)
            manifest_rows.append(row)

    # 2. Discover & validate labeled training pool (real-receipt/ + edited-receipt/).
    samples, bank_names = discover_receipts(real_dir, edited_dir)

    stems_by_bank_label: dict[tuple[str, str], set[str]] = defaultdict(set)
    for path, bank, label, _ in samples:
        stems_by_bank_label[(bank, label)].add(path.stem.casefold())
    paired_stems_by_bank: dict[str, set[str]] = {
        bank: stems_by_bank_label[(bank, "real")]
        & stems_by_bank_label[(bank, "edited")]
        for bank in bank_names
    }

    labeled_by_sha: dict[str, list[tuple[Path, str, str, str, dict[str, Any]]]] = (
        defaultdict(list)
    )
    for path, bank, label, group_id in samples:
        info = inspect_safe(path)
        if info is None:
            continue
        sha = _sha256(path)
        labeled_by_sha[sha].append((path, bank, label, group_id, info))

    # Reject any exact-content conflicting labels immediately.
    for sha, entries in labeled_by_sha.items():
        labels = {(entry[1], entry[2]) for entry in entries}
        if len(labels) > 1:
            conflicts = [
                entry[0].relative_to(dataset_dir).as_posix() for entry in entries
            ]
            raise ValueError(
                f"Conflicting bank/authenticity labels for identical image content "
                f"(sha256={sha[:12]}): {conflicts}"
            )

    kept_labeled_samples: list[tuple[Path, str, str, str]] = []
    kept_info_by_path: dict[Path, dict[str, Any]] = {}
    kept_sha_by_path: dict[Path, str] = {}

    for sha, entries in sorted(labeled_by_sha.items()):
        bank = entries[0][1]
        label = entries[0][2]
        paths = [entry[0] for entry in entries]
        rel_paths = [p.relative_to(dataset_dir).as_posix() for p in paths]

        # Check leakage against frozen unseen benchmark first.
        if sha in benchmark_hashes:
            for path, _, _, group_id, info in entries:
                destination = _move_to_quarantine(
                    path, dataset_dir, "leakage_with_test", apply=apply
                )
                quarantine_actions.append(
                    {
                        "action": "quarantine_leakage",
                        "source": path.relative_to(dataset_dir).as_posix(),
                        "destination": destination.relative_to(dataset_dir).as_posix(),
                        "reason": f"Exact match with benchmark {benchmark_hashes[sha]}",
                    }
                )
                manifest_rows.append(
                    {
                        "rel_path": destination.relative_to(dataset_dir).as_posix()
                        if apply
                        else path.relative_to(dataset_dir).as_posix(),
                        "filename": path.name,
                        "source_folder": f"{label}-receipt/{bank}",
                        "role": "quarantined_leakage",
                        "bank": bank,
                        "label": label,
                        "edit_type": "none" if label == "real" else "unspecified",
                        "receipt_group_id": group_id,
                        "is_paired": path.stem.casefold() in paired_stems_by_bank[bank],
                        "assigned_split": "quarantined",
                        "sha256": sha,
                        "extension": info["extension"],
                        "width": info["width"],
                        "height": info["height"],
                        "aspect_ratio": info["aspect_ratio"],
                        "file_size_bytes": info["file_size_bytes"],
                        "resolution_tier": info["resolution_tier"],
                        "notes": f"leakage_matches={','.join(benchmark_hashes[sha])}",
                    }
                )
            continue

        canonical = _choose_canonical_path(paths, paired_stems_by_bank[bank])
        for path, _, _, group_id, info in entries:
            if path == canonical:
                kept_labeled_samples.append((path, bank, label, group_id))
                kept_info_by_path[path] = info
                kept_sha_by_path[path] = sha
            else:
                destination = _move_to_quarantine(
                    path, dataset_dir, "duplicates", apply=apply
                )
                quarantine_actions.append(
                    {
                        "action": "quarantine_duplicate",
                        "source": path.relative_to(dataset_dir).as_posix(),
                        "destination": destination.relative_to(dataset_dir).as_posix(),
                        "reason": f"Exact duplicate of {canonical.relative_to(dataset_dir).as_posix()}",
                    }
                )
                manifest_rows.append(
                    {
                        "rel_path": destination.relative_to(dataset_dir).as_posix()
                        if apply
                        else path.relative_to(dataset_dir).as_posix(),
                        "filename": path.name,
                        "source_folder": f"{label}-receipt/{bank}",
                        "role": "quarantined_duplicate",
                        "bank": bank,
                        "label": label,
                        "edit_type": "none" if label == "real" else "unspecified",
                        "receipt_group_id": group_id,
                        "is_paired": path.stem.casefold() in paired_stems_by_bank[bank],
                        "assigned_split": "quarantined",
                        "sha256": sha,
                        "extension": info["extension"],
                        "width": info["width"],
                        "height": info["height"],
                        "aspect_ratio": info["aspect_ratio"],
                        "file_size_bytes": info["file_size_bytes"],
                        "resolution_tier": info["resolution_tier"],
                        "notes": f"kept={canonical.relative_to(dataset_dir).as_posix()}",
                    }
                )
        _ = rel_paths

    # Assign leakage-free splits using the exact project splitter.
    train_s, val_s, test_s = split_receipts(kept_labeled_samples, seed=seed)
    split_by_path: dict[Path, str] = {}
    for split_name, split_list in (
        ("train", train_s),
        ("validation", val_s),
        ("test", test_s),
    ):
        for sample in split_list:
            split_by_path[sample[0]] = split_name

    clean_labeled_rows: list[dict[str, Any]] = []
    kept_labeled_hashes: set[str] = set()
    for path, bank, label, group_id in sorted(
        kept_labeled_samples, key=lambda s: s[0].as_posix()
    ):
        info = kept_info_by_path[path]
        sha = kept_sha_by_path[path]
        kept_labeled_hashes.add(sha)
        row = {
            "rel_path": path.relative_to(dataset_dir).as_posix(),
            "filename": path.name,
            "source_folder": f"{label}-receipt/{bank}",
            "role": "training_pool",
            "bank": bank,
            "label": label,
            "edit_type": "none" if label == "real" else "unspecified",
            "receipt_group_id": group_id,
            "is_paired": path.stem.casefold() in paired_stems_by_bank[bank],
            "assigned_split": split_by_path[path],
            "sha256": sha,
            "extension": info["extension"],
            "width": info["width"],
            "height": info["height"],
            "aspect_ratio": info["aspect_ratio"],
            "file_size_bytes": info["file_size_bytes"],
            "resolution_tier": info["resolution_tier"],
            "notes": "",
        }
        clean_labeled_rows.append(row)
        manifest_rows.append(row)

    # 3. Clean & deduplicate unlabeled staging folder (AC Transaction).
    staging_kept_count = 0
    staging_hashes: set[str] = set()
    if staging_dir.is_dir():
        staging_by_sha: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
        for path in sorted(p for p in staging_dir.rglob("*") if p.is_file()):
            info = inspect_safe(path)
            if info is None:
                continue
            staging_by_sha[_sha256(path)].append((path, info))

        for sha, entries in sorted(staging_by_sha.items()):
            if sha in benchmark_hashes or sha in kept_labeled_hashes:
                category = (
                    "leakage_with_test" if sha in benchmark_hashes else "duplicates"
                )
                reason = (
                    f"Exact match with benchmark {benchmark_hashes[sha]}"
                    if sha in benchmark_hashes
                    else "Exact match with existing labeled training pool"
                )
                action = (
                    "quarantine_leakage"
                    if sha in benchmark_hashes
                    else "quarantine_duplicate"
                )
                role = (
                    "quarantined_leakage"
                    if sha in benchmark_hashes
                    else "quarantined_duplicate"
                )
                for path, info in entries:
                    destination = _move_to_quarantine(
                        path, dataset_dir, category, apply=apply
                    )
                    quarantine_actions.append(
                        {
                            "action": action,
                            "source": path.relative_to(dataset_dir).as_posix(),
                            "destination": destination.relative_to(dataset_dir).as_posix(),
                            "reason": reason,
                        }
                    )
                    manifest_rows.append(
                        {
                            "rel_path": destination.relative_to(dataset_dir).as_posix()
                            if apply
                            else path.relative_to(dataset_dir).as_posix(),
                            "filename": path.name,
                            "source_folder": AC_STAGING_DIRNAME,
                            "role": role,
                            "bank": "ACLEDA",
                            "label": "unverified",
                            "edit_type": "unknown",
                            "receipt_group_id": f"acleda:{path.stem.casefold()}",
                            "is_paired": False,
                            "assigned_split": "quarantined",
                            "sha256": sha,
                            "extension": info["extension"],
                            "width": info["width"],
                            "height": info["height"],
                            "aspect_ratio": info["aspect_ratio"],
                            "file_size_bytes": info["file_size_bytes"],
                            "resolution_tier": info["resolution_tier"],
                            "notes": reason,
                        }
                    )
                continue

            canonical = _choose_canonical_path([p for p, _ in entries], set())
            for path, info in entries:
                if path == canonical:
                    staging_kept_count += 1
                    staging_hashes.add(sha)
                    manifest_rows.append(
                        {
                            "rel_path": path.relative_to(dataset_dir).as_posix(),
                            "filename": path.name,
                            "source_folder": AC_STAGING_DIRNAME,
                            "role": "unlabeled_staging",
                            "bank": "ACLEDA",
                            "label": "unverified",
                            "edit_type": "unknown",
                            "receipt_group_id": f"acleda:{path.stem.casefold()}",
                            "is_paired": False,
                            "assigned_split": "pending_review",
                            "sha256": sha,
                            "extension": info["extension"],
                            "width": info["width"],
                            "height": info["height"],
                            "aspect_ratio": info["aspect_ratio"],
                            "file_size_bytes": info["file_size_bytes"],
                            "resolution_tier": info["resolution_tier"],
                            "notes": "confirm_real_label_before_moving_to_real-receipt/ACLEDA",
                        }
                    )
                else:
                    destination = _move_to_quarantine(
                        path, dataset_dir, "duplicates", apply=apply
                    )
                    quarantine_actions.append(
                        {
                            "action": "quarantine_duplicate",
                            "source": path.relative_to(dataset_dir).as_posix(),
                            "destination": destination.relative_to(dataset_dir).as_posix(),
                            "reason": f"Exact duplicate of {canonical.relative_to(dataset_dir).as_posix()}",
                        }
                    )
                    manifest_rows.append(
                        {
                            "rel_path": destination.relative_to(dataset_dir).as_posix()
                            if apply
                            else path.relative_to(dataset_dir).as_posix(),
                            "filename": path.name,
                            "source_folder": AC_STAGING_DIRNAME,
                            "role": "quarantined_duplicate",
                            "bank": "ACLEDA",
                            "label": "unverified",
                            "edit_type": "unknown",
                            "receipt_group_id": f"acleda:{path.stem.casefold()}",
                            "is_paired": False,
                            "assigned_split": "quarantined",
                            "sha256": sha,
                            "extension": info["extension"],
                            "width": info["width"],
                            "height": info["height"],
                            "aspect_ratio": info["aspect_ratio"],
                            "file_size_bytes": info["file_size_bytes"],
                            "resolution_tier": info["resolution_tier"],
                            "notes": f"kept={canonical.relative_to(dataset_dir).as_posix()}",
                        }
                    )

    # 4. Catalog reference-only drawn-box images (read-only).
    boxes_count = 0
    if boxes_dir.is_dir():
        for path in sorted(p for p in boxes_dir.rglob("*") if p.is_file()):
            info = inspect_safe(path)
            if info is None:
                continue
            boxes_count += 1
            bank = _parse_boxes_bank(path.name)
            note = "drawn_boxes_not_for_training"
            if bank not in set(bank_names):
                note += ";deferred_bank_out_of_scope"
            manifest_rows.append(
                {
                    "rel_path": path.relative_to(dataset_dir).as_posix(),
                    "filename": path.name,
                    "source_folder": BOXES_DIRNAME,
                    "role": "reference_only",
                    "bank": bank,
                    "label": "reference",
                    "edit_type": "none",
                    "receipt_group_id": f"boxes:{path.stem.casefold()}",
                    "is_paired": False,
                    "assigned_split": "none",
                    "sha256": _sha256(path),
                    "extension": info["extension"],
                    "width": info["width"],
                    "height": info["height"],
                    "aspect_ratio": info["aspect_ratio"],
                    "file_size_bytes": info["file_size_bytes"],
                    "resolution_tier": info["resolution_tier"],
                    "notes": note,
                }
            )

    # Final leakage verification across clean pools vs unseen benchmark.
    bench_hash_set = set(benchmark_hashes)
    remaining_leakage = len(
        (kept_labeled_hashes | staging_hashes) & bench_hash_set
    )
    shortcut_warnings = _build_shortcut_warnings(clean_labeled_rows, benchmark_rows)

    split_counts = Counter(row["assigned_split"] for row in clean_labeled_rows)
    bank_label_counts = Counter(
        f"{row['bank']}_{row['label']}" for row in clean_labeled_rows
    )
    paired_counts = Counter(
        row["bank"] for row in clean_labeled_rows if row["is_paired"]
    )
    benchmark_counts = Counter(
        f"{row['bank']}_{row['label']}" for row in benchmark_rows
    )
    benchmark_edit_counts = Counter(
        f"{row['bank']}_{row['edit_type']}"
        for row in benchmark_rows
        if row["label"] == "edited"
    )

    report: dict[str, Any] = {
        "mode": "apply" if apply else "dry_run",
        "random_seed": seed,
        "dataset_dir": str(dataset_dir),
        "bank_classes": bank_names,
        "training_pool": {
            "before_count": len(samples),
            "after_unique_count": len(clean_labeled_rows),
            "by_bank_label": dict(sorted(bank_label_counts.items())),
            "by_split": dict(sorted(split_counts.items())),
            "paired_image_count_by_bank": dict(sorted(paired_counts.items())),
        },
        "unlabeled_staging": {
            "folder": AC_STAGING_DIRNAME,
            "unique_new_count": staging_kept_count,
        },
        "unseen_benchmark": {
            "folder": BENCHMARK_DIRNAME,
            "count": len(benchmark_rows),
            "by_bank_label": dict(sorted(benchmark_counts.items())),
            "edited_by_type": dict(sorted(benchmark_edit_counts.items())),
        },
        "reference_only": {
            "folder": BOXES_DIRNAME,
            "count": boxes_count,
        },
        "quarantine": {
            "action_count": len(quarantine_actions),
            "duplicates_count": sum(
                1 for a in quarantine_actions if a["action"] == "quarantine_duplicate"
            ),
            "leakage_count": sum(
                1 for a in quarantine_actions if a["action"] == "quarantine_leakage"
            ),
            "actions": quarantine_actions,
        },
        "validation": {
            "corrupt_files": corrupt_files,
            "unsupported_files": unsupported_files,
            "remaining_exact_leakage_with_benchmark": remaining_leakage,
        },
        "shortcut_warnings": shortcut_warnings,
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    manifest_name = (
        "dataset_manifest.csv" if apply else "dataset_manifest_dry_run.csv"
    )
    report_name = (
        "phase1_cleaning_report.json"
        if apply
        else "phase1_cleaning_report_dry_run.json"
    )
    manifest_path = metrics_dir / manifest_name
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    report_path = metrics_dir / report_name
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["manifest_path"] = str(manifest_path)
    report["report_path"] = str(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Root dataset directory (default: config.DATASET_DIR).",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=METRICS_DIR,
        help="Directory to save the manifest CSV and JSON report.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move duplicates/leaks to dataset/_quarantine/. Omit for dry-run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducible split assignment.",
    )
    args = parser.parse_args()

    report = clean_dataset(
        dataset_dir=args.dataset_dir,
        metrics_dir=args.metrics_dir,
        apply=args.apply,
        seed=args.seed,
    )
    print(f"Mode: {report['mode']}")
    print(
        f"Training pool: {report['training_pool']['before_count']} -> "
        f"{report['training_pool']['after_unique_count']} unique images "
        f"({report['training_pool']['by_bank_label']})"
    )
    print(f"Split counts: {report['training_pool']['by_split']}")
    print(
        f"Unlabeled staging ({AC_STAGING_DIRNAME}): "
        f"{report['unlabeled_staging']['unique_new_count']} unique new images"
    )
    print(
        f"Unseen benchmark ({BENCHMARK_DIRNAME}): "
        f"{report['unseen_benchmark']['count']} images "
        f"({report['unseen_benchmark']['by_bank_label']})"
    )
    print(
        f"Quarantined: {report['quarantine']['duplicates_count']} duplicates, "
        f"{report['quarantine']['leakage_count']} leakage files"
    )
    print(
        "Remaining exact leakage vs benchmark: "
        f"{report['validation']['remaining_exact_leakage_with_benchmark']}"
    )
    print(f"Shortcut warnings: {len(report['shortcut_warnings'])}")
    for warning in report["shortcut_warnings"]:
        print(f"  - [{warning['type']}] {warning['message']}")
    print(f"Manifest: {report['manifest_path']}")
    print(f"Report: {report['report_path']}")


if __name__ == "__main__":
    main()
