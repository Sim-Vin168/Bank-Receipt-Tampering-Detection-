"""Compare a receipt with its original/reference image and highlight differences."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def _read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {path}")
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _fit_to_canvas(image: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def compare_receipts(
    suspect_path: Path,
    reference_path: Path,
    output_path: Path,
    difference_threshold: int = 40,
) -> dict[str, object]:
    """Align two same-layout receipts and save an image highlighting changed areas."""
    if not 0 <= difference_threshold <= 255:
        raise ValueError("difference_threshold must be between 0 and 255.")

    reference = _read_image(reference_path)
    suspect = _read_image(suspect_path)
    height, width = reference.shape[:2]
    suspect = _fit_to_canvas(suspect, width, height)

    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    suspect_gray = cv2.cvtColor(suspect, cv2.COLOR_BGR2GRAY)
    reference_blurred = cv2.GaussianBlur(reference_gray, (5, 5), 0)
    suspect_blurred = cv2.GaussianBlur(suspect_gray, (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        alignment_score, warp = cv2.findTransformECC(
            reference_blurred,
            suspect_blurred,
            warp,
            cv2.MOTION_AFFINE,
            (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                150,
                1e-6,
            ),
        )
    except cv2.error as error:
        raise RuntimeError(
            "Could not align the images. Use clear images of the same receipt "
            "layout with the receipt fully visible."
        ) from error

    aligned = cv2.warpAffine(
        suspect,
        warp,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    reference_smooth = cv2.GaussianBlur(reference_gray, (3, 3), 0)
    aligned_smooth = cv2.GaussianBlur(aligned_gray, (3, 3), 0)
    difference = cv2.absdiff(reference_smooth, aligned_smooth)
    _, changed_mask = cv2.threshold(
        difference, difference_threshold, 255, cv2.THRESH_BINARY
    )
    changed_mask = cv2.morphologyEx(
        changed_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
    )

    heatmap = cv2.applyColorMap(difference, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(reference, 0.55, heatmap, 0.45, 0)
    highlight_mask = cv2.dilate(
        changed_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    )
    overlay = reference.copy()
    overlay[highlight_mask > 0] = blended[highlight_mask > 0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"Could not write comparison image: {output_path}")

    changed_fraction = float(np.count_nonzero(changed_mask) / changed_mask.size)
    return {
        "alignment_score": float(alignment_score),
        "changed_fraction": changed_fraction,
        "output_path": output_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Visually compare a receipt with its original/reference. "
            "This highlights differences; it does not prove fraud."
        )
    )
    parser.add_argument("suspect", type=Path, help="Receipt image to inspect")
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Original/reference image of the same receipt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results") / "plots" / "receipt_comparison.png",
        help="Where to save the highlighted comparison image",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=40,
        help="Pixel difference threshold from 0 to 255 (default: 40)",
    )
    args = parser.parse_args()

    result = compare_receipts(
        args.suspect,
        args.reference,
        args.output,
        difference_threshold=args.threshold,
    )
    print(f"Alignment score: {result['alignment_score']:.3f}")
    print(f"Pixels flagged as different: {result['changed_fraction']:.2%}")
    print(f"Review image: {result['output_path']}")
    print(
        "Differences require human review. They may come from edits, "
        "resizing, compression, or capture conditions."
    )


if __name__ == "__main__":
    main()
