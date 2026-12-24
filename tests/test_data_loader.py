import tempfile
import unittest
from pathlib import Path

from src.data_loader import BANK_SAMPLE, split_receipts


class SplitReceiptsTests(unittest.TestCase):
    def test_identical_images_stay_in_the_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples: list[BANK_SAMPLE] = []
            for index in range(6):
                image_path = root / f"image-{index}.jpg"
                image_path.write_bytes(b"duplicate" if index < 2 else f"image-{index}".encode())
                samples.append(
                    (image_path, "ABA", "real", f"ABA:image-{index}")
                )

            splits = split_receipts(samples, seed=42)
            split_by_path = {
                sample[0]: split_name
                for split_name, split in zip(("train", "validation", "test"), splits)
                for sample in split
            }

            self.assertEqual(split_by_path[samples[0][0]], split_by_path[samples[1][0]])

    def test_identical_images_with_conflicting_labels_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jpg"
            second = Path(directory) / "second.jpg"
            first.write_bytes(b"same image")
            second.write_bytes(b"same image")
            samples: list[BANK_SAMPLE] = [
                (first, "ABA", "real", "ABA:first"),
                (second, "ABA", "edited", "ABA:second"),
            ]

            with self.assertRaisesRegex(ValueError, "conflicting"):
                split_receipts(samples, seed=42)


if __name__ == "__main__":
    unittest.main()
