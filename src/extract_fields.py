"""Detect semantic receipt fields and read each detected crop with Tesseract."""

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
import pytesseract

from src.field_detection import build_field_detector


def extract_fields(
    image_path: Path,
    model_path: Path,
    languages: str = "khm+eng",
    score_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Field detector checkpoint not found: {model_path}")
    tesseract_command = os.environ.get("TESSERACT_CMD")
    if tesseract_command:
        pytesseract.pytesseract.tesseract_cmd = tesseract_command
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    class_names = checkpoint["field_classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_field_detector(num_classes=len(class_names) + 1, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image_tensor = torch.from_numpy(np.array(image, copy=True))
        image_tensor = image_tensor.permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            prediction = model([image_tensor.to(device)])[0]

        results: list[dict[str, Any]] = []
        for box, label, score in zip(
            prediction["boxes"].cpu(),
            prediction["labels"].cpu(),
            prediction["scores"].cpu(),
        ):
            if float(score) < score_threshold:
                continue
            left, top, right, bottom = [
                max(0, int(round(value))) for value in box.tolist()
            ]
            right = min(right, image.width)
            bottom = min(bottom, image.height)
            crop = image.crop((left, top, right, bottom))
            text = pytesseract.image_to_string(
                crop, lang=languages, config="--oem 1 --psm 6"
            ).strip()
            results.append(
                {
                    "field": class_names[int(label) - 1],
                    "box": [left, top, right, bottom],
                    "detector_score": float(score),
                    "text": text,
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/final/receipt_field_detector.pth"),
    )
    parser.add_argument("--lang", default="khm+eng")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not args.lang.strip():
        parser.error("--lang cannot be empty.")
    if not 0 < args.score_threshold < 1:
        parser.error("--score-threshold must be between 0 and 1.")
    results = extract_fields(args.image, args.model, args.lang, args.score_threshold)
    for result in results:
        print(
            f"{result['field']}: {result['text'] or '[no OCR text]'} "
            f"(box={result['box']}, score={result['detector_score']:.3f})"
        )


if __name__ == "__main__":
    main()
