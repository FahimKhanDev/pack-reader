"""Barcode decoding with zxing-cpp and a small OpenCV retry ladder.

Ladder (stop at the first success): raw → grayscale + CLAHE → 2x upscale → sharpen.
Retail formats (EAN-13, EAN-8, UPC-A, UPC-E) are preferred when several codes are found.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
import zxingcpp

from . import config, preprocess
from .models import BarcodeResult, Point

log = logging.getLogger(__name__)


def _format_name(fmt: object) -> str:
    name = getattr(fmt, "name", None) or str(fmt).split(".")[-1]
    return name.replace("-", "").replace("_", "").upper()


def _polygon(result: object, scale: float) -> list[Point]:
    pos = result.position
    corners = (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)
    return [(round(p.x / scale), round(p.y / scale)) for p in corners]


def _attempts(img: np.ndarray) -> list[tuple[str, Callable[[], tuple[np.ndarray, float]]]]:
    """Lazily built ladder steps: (name, fn returning (image, scale vs original))."""
    cache: dict[str, np.ndarray] = {}

    def gray_clahe() -> np.ndarray:
        if "clahe" not in cache:
            cache["clahe"] = preprocess.clahe(preprocess.to_gray(img))
        return cache["clahe"]

    def upscaled() -> np.ndarray:
        if "up" not in cache:
            cache["up"] = preprocess.upscale(gray_clahe(), 2.0)
        return cache["up"]

    return [
        ("raw", lambda: (img, 1.0)),  # zxing-cpp 3.x accepts BGR arrays directly
        ("clahe", lambda: (gray_clahe(), 1.0)),
        ("upscale", lambda: (upscaled(), 2.0)),
        ("sharpen", lambda: (preprocess.sharpen(upscaled()), 2.0)),
    ]


def _pick(results: Sequence[object]) -> object | None:
    valid = [r for r in results if getattr(r, "valid", True) and r.text]
    if not valid:
        return None
    retail = [r for r in valid if _format_name(r.format) in config.RETAIL_FORMATS]
    return (retail or valid)[0]


def _is_retail(result: object) -> bool:
    return _format_name(result.format) in config.RETAIL_FORMATS


def read_barcode(image: np.ndarray, image_index: int = 0) -> BarcodeResult:
    """Decode the best barcode in one BGR image.

    Stops at the first rung that finds a retail code. A non-retail code (e.g. a QR code with a
    URL) is only kept as a fallback, so it never ends the search for the product barcode.
    """
    fallback: BarcodeResult | None = None
    for name, build in _attempts(image):
        variant, scale = build()
        try:
            results = zxingcpp.read_barcodes(variant)
        except Exception as exc:  # zxing raises on odd buffers; treat as a miss
            log.debug("zxing failed on attempt %s: %s", name, exc)
            continue
        best = _pick(results)
        if best is None:
            continue
        found = BarcodeResult(
            found=True,
            text=best.text,
            format=_format_name(best.format),
            attempt=name,
            polygon=_polygon(best, scale),
            image_index=image_index,
            candidates=[r.text for r in results if r.text],
        )
        if _is_retail(best):
            log.info("Barcode %s (%s) on attempt '%s'", best.text, found.format, name)
            return found
        fallback = fallback or found
    if fallback:
        log.info("Only a non-retail code found: %s (%s)", fallback.text, fallback.format)
        return fallback
    return BarcodeResult(found=False)


def read_barcode_multi(images: Sequence[np.ndarray]) -> BarcodeResult:
    """Search every given image (e.g. front and back) and return the first hit."""
    for idx, img in enumerate(images):
        result = read_barcode(img, image_index=idx)
        if result.found:
            return result
    return BarcodeResult(found=False)
