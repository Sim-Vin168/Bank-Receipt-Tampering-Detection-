import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.clean_dataset import clean_dataset


def _save_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (80, 100)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


class CleanDatasetTests(unittest.TestCase):
    def _build_fixture(self, root: Path) -> tuple[Path, Path]:
        dataset_dir = root / "dataset"
        metrics_dir = root / "metrics"
        for bank_idx, bank in enumerate(("ABA", "ACLEDA")):
            for idx in range(10):
                color = ((idx * 23 + bank_idx * 40) % 255, (idx * 17) % 255, (bank_idx * 80 + idx * 9) % 255)
                _save_image(dataset_dir / "real-receipt" / bank / f"rec_{idx:03d}.jpg", color)
                edit_color = ((color[0] + 10) % 255, color[1], color[2])
                _save_image(dataset_dir / "edited-receipt" / bank / f"rec_{idx:03d}.jpg", edit_color)
        return dataset_dir, metrics_dir

    def test_dry_run_leaves_files_in_place_and_apply_quarantines_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir, metrics_dir = self._build_fixture(Path(tmp))
            # Duplicate of paired real ABA rec_000.jpg with a generic name.
            src = dataset_dir / "real-receipt" / "ABA" / "rec_000.jpg"
            dup = dataset_dir / "real-receipt" / "ABA" / "photo_999.jpg"
            dup.write_bytes(src.read_bytes())

            # Unseen benchmark + leak in AC Transaction.
            bench = dataset_dir / "Testing Transaction" / "acleda_001_real.jpg"
            _save_image(bench, (1, 2, 3))
            leak = dataset_dir / "AC Transaction" / "photo_71.jpg"
            leak.parent.mkdir(parents=True, exist_ok=True)
            leak.write_bytes(bench.read_bytes())

            dry = clean_dataset(dataset_dir=dataset_dir, metrics_dir=metrics_dir, apply=False)
            self.assertEqual(dry["quarantine"]["duplicates_count"], 1)
            self.assertEqual(dry["quarantine"]["leakage_count"], 1)
            self.assertTrue(dup.exists())
            self.assertTrue(leak.exists())

            applied = clean_dataset(dataset_dir=dataset_dir, metrics_dir=metrics_dir, apply=True)
            self.assertEqual(applied["validation"]["remaining_exact_leakage_with_benchmark"], 0)
            self.assertTrue(src.exists(), "Canonical paired stem must be preserved")
            self.assertFalse(dup.exists())
            self.assertFalse(leak.exists())
            self.assertTrue(bench.exists(), "Frozen benchmark must never be moved")

            manifest = metrics_dir / "dataset_manifest.csv"
            with manifest.open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertTrue(any(row["role"] == "quarantined_leakage" for row in rows))
            self.assertTrue(any(row["role"] == "quarantined_duplicate" for row in rows))

    def test_conflicting_labels_for_identical_image_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir, metrics_dir = self._build_fixture(Path(tmp))
            real_img = dataset_dir / "real-receipt" / "ABA" / "rec_000.jpg"
            conflict_img = dataset_dir / "edited-receipt" / "ABA" / "conflict.jpg"
            conflict_img.write_bytes(real_img.read_bytes())

            with self.assertRaisesRegex(ValueError, "Conflicting"):
                clean_dataset(dataset_dir=dataset_dir, metrics_dir=metrics_dir, apply=False)


if __name__ == "__main__":
    unittest.main()
