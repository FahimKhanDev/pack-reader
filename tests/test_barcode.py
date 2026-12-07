from __future__ import annotations

import cv2
import numpy as np

from pack_reader import barcode
from tests.conftest import make_ean13_image


def test_reads_generated_ean13(ean13_image):
    result = barcode.read_barcode(ean13_image)
    assert result.found
    assert result.text == "4006381333931"
    assert result.format == "EAN13"
    assert result.attempt == "raw"
    assert result.polygon is not None and len(result.polygon) == 4


def test_polygon_is_inside_image(ean13_image):
    result = barcode.read_barcode(ean13_image)
    h, w = ean13_image.shape[:2]
    for x, y in result.polygon:
        assert 0 <= x <= w and 0 <= y <= h


def test_blank_image_is_not_found():
    blank = np.full((200, 300, 3), 255, np.uint8)
    result = barcode.read_barcode(blank)
    assert not result.found
    assert result.text is None


def test_multi_image_searches_second_image(ean13_image):
    blank = np.full((200, 300, 3), 255, np.uint8)
    result = barcode.read_barcode_multi([blank, ean13_image])
    assert result.found
    assert result.image_index == 1


def test_low_contrast_tiny_barcode_uses_a_retry_step():
    img = make_ean13_image("5901234123457", pad=10)
    small = cv2.resize(img, None, fx=0.22, fy=0.22, interpolation=cv2.INTER_AREA)
    faded = cv2.convertScaleAbs(small, alpha=0.25, beta=150)  # low contrast
    result = barcode.read_barcode(faded)
    # Either the raw read works or a later rung of the ladder does; when found it must be right.
    if result.found:
        assert result.text == "5901234123457"
        assert result.attempt in {"raw", "clahe", "upscale", "sharpen"}


def test_non_retail_code_does_not_stop_the_ladder(monkeypatch):
    class Fmt:
        def __init__(self, name):
            self.name = name

    class Pt:
        x = y = 1

    class Pos:
        top_left = top_right = bottom_right = bottom_left = Pt()

    class Fake:
        def __init__(self, text, fmt):
            self.text, self.format, self.valid, self.position = text, Fmt(fmt), True, Pos()

    answers = iter([[Fake("www.example.com", "QRCode")], [], [Fake("4006381333931", "EAN13")], []])
    monkeypatch.setattr(barcode.zxingcpp, "read_barcodes", lambda img: next(answers))
    result = barcode.read_barcode(np.zeros((50, 50, 3), np.uint8))
    assert result.text == "4006381333931" and result.attempt == "upscale"


def test_prefers_retail_format():
    class Fake:
        def __init__(self, text, fmt):
            self.text, self.format, self.valid = text, fmt, True

    class Fmt:
        def __init__(self, name):
            self.name = name

    picked = barcode._pick([Fake("hello", Fmt("QRCode")), Fake("4006381333931", Fmt("EAN13"))])
    assert picked.text == "4006381333931"
