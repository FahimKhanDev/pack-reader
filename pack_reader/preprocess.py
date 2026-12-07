"""OpenCV helpers: image loading, barcode retry variants and the OCR pass-2 pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from . import config

log = logging.getLogger(__name__)


class UnreadableImageError(ValueError):
    """Raised when a file cannot be decoded as an image."""


def load_image(source: str | Path | np.ndarray) -> np.ndarray:
    """Load an image as BGR uint8. Accepts a path or an already-decoded array.

    Uses imdecode on raw bytes so non-ASCII Windows paths work; EXIF orientation is applied.
    """
    if isinstance(source, np.ndarray):
        img = source
    else:
        path = Path(source)
        if not path.is_file():
            raise UnreadableImageError(f"Image not found: {path}")
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            hint = " (HEIC is not supported: export as JPEG)" if path.suffix.lower() in {".heic", ".heif"} else ""
            raise UnreadableImageError(f"Could not decode image: {path}{hint}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        raise UnreadableImageError(f"Unsupported image dtype {img.dtype}")
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def clahe(gray: np.ndarray) -> np.ndarray:
    op = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_TILE)
    return op.apply(gray)


def resize_long_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the long side is at most `max_side`. Returns (image, scale)."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return img, 1.0
    scale = max_side / long_side
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA), scale


def upscale_to_min_side(img: np.ndarray, min_long_side: int) -> tuple[np.ndarray, float]:
    """Upscale small images so the long side is at least `min_long_side`."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side >= min_long_side:
        return img, 1.0
    scale = min_long_side / long_side
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC), scale


def upscale(img: np.ndarray, factor: float = 2.0) -> np.ndarray:
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def sharpen(gray: np.ndarray) -> np.ndarray:
    """Unsharp mask."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0)
    return cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)


def binarize_and_close(gray: np.ndarray, text_is_dark: bool) -> np.ndarray:
    """Adaptive threshold + morphological closing, returned as dark text on white.

    The text is made the white foreground before closing, so the closing (dilate then erode)
    bridges the gaps between dot-matrix / inkjet dots instead of erasing them.
    """
    mode = cv2.THRESH_BINARY_INV if text_is_dark else cv2.THRESH_BINARY
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, config.ADAPTIVE_BLOCK, config.ADAPTIVE_C
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.MORPH_KERNEL)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return cv2.bitwise_not(closed)


def date_pass2_variants(img: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    """OCR pass 2 inputs: gray → CLAHE → adaptive threshold → closing, normal and inverted.

    Returns (name, image, scale) where scale maps original coordinates to variant coordinates.
    """
    gray = to_gray(img)
    gray, down = resize_long_side(gray, config.OCR_PASS2_MAX_SIDE)
    gray, up = upscale_to_min_side(gray, config.OCR_PASS2_MIN_SIDE)
    scale = down * up
    enhanced = clahe(gray)
    return [
        ("dark_text", binarize_and_close(enhanced, text_is_dark=True), scale),
        ("inverted", binarize_and_close(enhanced, text_is_dark=False), scale),
    ]


def annotate(images: list[np.ndarray], barcode_polygon: list | None, barcode_index: int | None,
             barcode_label: str | None, date_bbox: list | None, date_index: int | None,
             date_label: str | None) -> list[np.ndarray]:
    """Draw the barcode polygon (green) and the OCR date box (orange) on copies of the images."""
    out = [img.copy() for img in images]
    for poly, idx, label, color in (
        (barcode_polygon, barcode_index, barcode_label, (40, 180, 40)),
        (date_bbox, date_index, date_label, (0, 140, 255)),
    ):
        if not poly or idx is None or idx >= len(out):
            continue
        img = out[idx]
        thickness = max(2, round(max(img.shape[:2]) / 400))
        pts = np.array(poly, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)
        if label:
            x, y = int(pts[:, 0, 0].min()), int(pts[:, 0, 1].min())
            scale = max(0.6, max(img.shape[:2]) / 1400)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            y_text = y - 8 if y - th - 12 > 0 else y + th + 12
            cv2.rectangle(img, (x, y_text - th - 6), (x + tw + 6, y_text + 6), color, -1)
            cv2.putText(img, label, (x + 3, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                        max(1, thickness - 1), cv2.LINE_AA)
    return out


def downscale_for_vlm(img: np.ndarray, max_side: int = config.VLM_MAX_SIDE) -> np.ndarray:
    return resize_long_side(img, max_side)[0]


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()
