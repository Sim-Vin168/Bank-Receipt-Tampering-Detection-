import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.field_detection import (
    ReceiptFieldDataset,
    load_field_annotations,
    split_field_images,
)


class FieldDetectionDataTests(unittest.TestCase):
    def test_coco_boxes_are_converted_and_relative_image_paths_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "images" / "receipt.jpg"
            image_path.parent.mkdir()
            Image.new("RGB", (100, 80), "white").save(image_path)
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "id": 1,
                                "file_name": "images/receipt.jpg",
                                "width": 100,
                                "height": 80,
                            }
                        ],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 1,
                                "category_id": 1,
                                "bbox": [10, 20, 30, 15],
                            }
                        ],
                        "categories": [{"id": 1, "name": "amount"}],
                    }
                ),
                encoding="utf-8",
            )

            records, classes = load_field_annotations(annotation_path)
            image, target = ReceiptFieldDataset(records)[0]

            self.assertEqual(classes, ["amount"])
            self.assertEqual(tuple(image.shape), (3, 80, 100))
            self.assertEqual(target["boxes"].tolist(), [[10.0, 20.0, 40.0, 35.0]])
            self.assertEqual(target["labels"].tolist(), [1])

    def test_invalid_box_outside_image_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (20, 20), "white").save(root / "receipt.jpg")
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps(
                    {
                        "images": [
                            {"id": 1, "file_name": "receipt.jpg", "width": 20, "height": 20}
                        ],
                        "annotations": [
                            {
                                "id": 1,
                                "image_id": 1,
                                "category_id": 1,
                                "bbox": [15, 15, 10, 10],
                            }
                        ],
                        "categories": [{"id": 1, "name": "amount"}],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Invalid or out-of-image"):
                load_field_annotations(annotation_path)

    def test_original_and_edited_matching_stems_stay_in_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = []
            for index in range(10):
                for label in ("real-receipt", "edited-receipt"):
                    image_path = root / label / "ABA" / f"receipt-{index}.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image_path.write_bytes(f"{label}-{index}".encode())
                    images.append({"path": image_path, "id": len(images)})

            splits = split_field_images(images, seed=42)
            split_by_path = {
                image["path"]: split_name
                for split_name, split in zip(("train", "validation", "test"), splits)
                for image in split
            }
            for index in range(10):
                real_path = root / "real-receipt" / "ABA" / f"receipt-{index}.jpg"
                edited_path = root / "edited-receipt" / "ABA" / f"receipt-{index}.jpg"
                self.assertEqual(split_by_path[real_path], split_by_path[edited_path])

    def test_identical_images_with_different_names_stay_in_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = []
            for index in range(4):
                image_path = root / "ABA" / f"receipt-{index}.jpg"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(b"same content" if index < 2 else str(index).encode())
                images.append({"path": image_path, "id": index})

            splits = split_field_images(images, seed=42)
            split_by_path = {
                image["path"]: split_name
                for split_name, split in zip(("train", "validation", "test"), splits)
                for image in split
            }

            self.assertEqual(split_by_path[images[0]["path"]], split_by_path[images[1]["path"]])


if __name__ == "__main__":
    unittest.main()
