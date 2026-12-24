"""Optional PaddleOCR adapter returning text, scores, and detected text boxes."""

import json
from pathlib import Path
from typing import Any


def _as_list(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def extract_with_paddleocr(image_path: Path) -> dict[str, Any]:
    """Run PaddleOCR 3.x on an image and preserve its text-region coordinates."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")
    try:
        from paddleocr import PaddleOCR
    except ImportError as error:
        raise RuntimeError(
            "PaddleOCR is optional and is not installed. Install it with "
            "`python -m pip install -r requirements-paddle.txt`."
        ) from error

    engine = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    raw_results = engine.predict(input=str(image_path))

    regions: list[dict[str, Any]] = []
    for result in raw_results:
        payload = result.json
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            raise RuntimeError("PaddleOCR returned an unsupported result format.")
        details = payload.get("res", payload)
        if not isinstance(details, dict):
            raise RuntimeError("PaddleOCR returned an unsupported OCR result.")

        texts = _as_list(details.get("rec_texts", []))
        scores = _as_list(details.get("rec_scores", []))
        polygons = _as_list(details.get("dt_polys", []))
        for index, text in enumerate(texts):
            score = scores[index] if index < len(scores) else None
            polygon = polygons[index] if index < len(polygons) else None
            regions.append(
                {
                    "text": str(text),
                    "score": float(score) if score is not None else None,
                    "polygon": polygon,
                }
            )

    return {
        "image": str(image_path),
        "engine": "PaddleOCR",
        "recognized_text": "\n".join(
            region["text"] for region in regions if region["text"]
        ),
        "regions": regions,
        "note": (
            "OCR text and confidence are estimates. Check Khmer-language support "
            "for the selected PaddleOCR recognition model; compare with Tesseract "
            "where appropriate."
        ),
    }
