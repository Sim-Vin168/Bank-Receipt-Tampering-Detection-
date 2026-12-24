"""Predict bank layout and real/edited appearance from one receipt image."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from config import RECEIPT_MODEL_PATH
from src.model import build_model
from src.ocr import extract_receipt_info
from src.paddle_ocr import extract_with_paddleocr
from src.preprocessing import build_transform


def predict_receipt(
    image_path: Path, model_path: Path = RECEIPT_MODEL_PATH
) -> dict[str, Any]:
    """Predict bank and image class; neither output establishes authenticity."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run `python -m src.train` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    bank_classes = checkpoint["bank_classes"]
    authenticity_classes = checkpoint["authenticity_classes"]
    model = build_model(num_banks=len(bank_classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = build_transform()(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        bank_logits, authenticity_logits = model(tensor)
        bank_probabilities = torch.softmax(bank_logits, dim=1)[0]
        authenticity_probabilities = torch.softmax(authenticity_logits, dim=1)[0]

    bank_index = int(bank_probabilities.argmax().item())
    authenticity_index = int(authenticity_probabilities.argmax().item())
    return {
        "image": str(image_path),
        "bank_layout": {
            "label": bank_classes[bank_index],
            "uncalibrated_score": float(bank_probabilities[bank_index].item()),
        },
        "image_appearance": {
            "label": authenticity_classes[authenticity_index],
            "uncalibrated_score": float(
                authenticity_probabilities[authenticity_index].item()
            ),
            "warning": (
                "Experimental real/edited image classification, not a finding "
                "that the transaction is genuine or fraudulent."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a receipt image")
    parser.add_argument(
        "--ocr-engine",
        choices=("none", "paddle", "tesseract", "both"),
        default="none",
        help="Optionally extract text; PaddleOCR includes text locations",
    )
    args = parser.parse_args()

    result = predict_receipt(args.image)
    if args.ocr_engine in ("paddle", "both"):
        result["paddle_ocr"] = extract_with_paddleocr(args.image)
    if args.ocr_engine in ("tesseract", "both"):
        result["tesseract_ocr"] = extract_receipt_info(args.image)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
