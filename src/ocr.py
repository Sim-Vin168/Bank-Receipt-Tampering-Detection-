"""Extract receipt text and compare OCR text with user-provided expected values."""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageOps
from pytesseract import TesseractNotFoundError
from pytesseract.pytesseract import TesseractError


KHMER_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
AMOUNT_PATTERN = re.compile(
    r"(?<![\w])(?:"
    r"(?:US\$|\$)\s*[+-]?\d[\d,]*(?:\.\d{1,2})?"
    r"|[+-]?\d[\d,]*(?:\.\d{1,2})?\s*"
    r"(?:USD|KHR|៛|រៀល|ដុល្លារ)"
    r")",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"(?<!\d)(?:\d[\s-]?){7,19}\d(?!\d)")
DATE_PATTERN = re.compile(
    r"\b(?:\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|"
    r"\d{1,2}:\d{2}(?:\s*[AP]M)?|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[a-z]*\.?\s+\d{1,2},?\s+\d{2,4})\b",
    re.IGNORECASE,
)
KHMER_DATE_MARKERS = ("ថ្ងៃ", "ខែ", "ឆ្នាំ")


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = " ".join(value.split()).strip(" :|,")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _extract_candidates(text: str) -> dict[str, list[str]]:
    normalized_text = text.translate(KHMER_DIGITS)
    lines = [line.strip() for line in normalized_text.splitlines() if line.strip()]
    amount_candidates = _unique(AMOUNT_PATTERN.findall(normalized_text))
    number_candidates = _unique(
        [
            match.group(0).strip()
            for match in NUMBER_PATTERN.finditer(normalized_text)
        ]
    )
    date_candidates = _unique(
        [
            match.group(0)
            for match in DATE_PATTERN.finditer(normalized_text)
        ]
        + [
            line
            for line in lines
            if any(marker in line for marker in KHMER_DATE_MARKERS)
        ]
    )
    return {
        "amount_candidates": amount_candidates,
        "long_number_candidates": number_candidates,
        "date_candidates": date_candidates,
    }


def _normalize_for_match(value: str) -> str:
    translated = value.translate(KHMER_DIGITS).casefold()
    return "".join(character for character in translated if character.isalnum())


def compare_expected_values(
    text: str, expected: dict[str, Any]
) -> dict[str, dict[str, str]]:
    """Check whether expected strings occur in OCR output; this is not verification."""
    normalized_text = _normalize_for_match(text)
    comparisons: dict[str, dict[str, str]] = {}
    for field, value in expected.items():
        expected_text = str(value).strip()
        normalized_expected = _normalize_for_match(expected_text)
        if not normalized_expected:
            raise ValueError(f"Expected value for {field!r} cannot be empty.")
        comparisons[field] = {
            "expected": expected_text,
            "ocr_text_match": (
                "found" if normalized_expected in normalized_text else "not found"
            ),
        }
    return comparisons


def extract_receipt_info(
    image_path: Path,
    languages: str = "khm+eng",
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Tesseract OCR and return text plus heuristic candidates."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {image_path}")
    if not languages.strip():
        raise ValueError("At least one OCR language is required.")

    tesseract_command = os.environ.get("TESSERACT_CMD")
    if tesseract_command:
        pytesseract.pytesseract.tesseract_cmd = tesseract_command

    try:
        installed_languages = set(pytesseract.get_languages(config=""))
    except TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract OCR is not installed or not on PATH. Install Tesseract and "
            "set TESSERACT_CMD to its executable if needed."
        ) from error
    except TesseractError as error:
        raise RuntimeError(
            "Tesseract could not start. Verify its installation and language-data setup."
        ) from error

    requested_languages = languages.split("+")
    missing_languages = sorted(set(requested_languages) - installed_languages)
    if missing_languages:
        raise RuntimeError(
            f"Tesseract language data missing: {', '.join(missing_languages)}. "
            "Install the Khmer (`khm`) and English (`eng`) language data, or pass "
            "languages that are installed with --lang."
        )

    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            text = pytesseract.image_to_string(
                image, lang=languages, config="--oem 1 --psm 6"
            ).strip()
    except TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract OCR is not installed or not on PATH. Install Tesseract and "
            "set TESSERACT_CMD to its executable if needed."
        ) from error
    except TesseractError as error:
        raise RuntimeError(f"Tesseract OCR failed: {error}") from error

    result: dict[str, Any] = {
        "image": str(image_path),
        "languages": languages,
        "text": text,
        "field_candidates": _extract_candidates(text),
        "recipient_name": None,
        "recipient_name_note": (
            "Not reliably parsed; review the OCR text and compare with trusted "
            "transaction details."
        ),
    }
    if expected is not None:
        result["expected_value_text_matches"] = compare_expected_values(
            text, expected
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read receipt text with OCR. Text matches against supplied expected "
            "values are not proof of authenticity."
        )
    )
    parser.add_argument("image", type=Path, help="Receipt image to read")
    parser.add_argument(
        "--lang",
        default="khm+eng",
        help="Installed Tesseract languages joined with '+': default khm+eng",
    )
    parser.add_argument(
        "--expected",
        type=Path,
        help="Optional JSON object of trusted values to look for in OCR text",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save the JSON result; JSON is printed regardless",
    )
    args = parser.parse_args()

    expected: dict[str, Any] | None = None
    if args.expected is not None:
        with args.expected.open(encoding="utf-8") as file:
            loaded_expected = json.load(file)
        if not isinstance(loaded_expected, dict):
            raise ValueError("Expected-values JSON must contain a JSON object.")
        expected = loaded_expected

    result = extract_receipt_info(args.image, args.lang, expected)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    print(serialized)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"\nSaved OCR result to: {args.output}")


if __name__ == "__main__":
    main()
