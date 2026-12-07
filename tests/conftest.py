from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_ean13_image(code: str = "4006381333931", pad: int = 40) -> np.ndarray:
    """Render an EAN-13 barcode with python-barcode (dev-only dependency) as a BGR array."""
    import barcode
    from barcode.writer import ImageWriter

    buf = io.BytesIO()
    barcode.get("ean13", code[:12], writer=ImageWriter()).write(buf, options={"write_text": True})
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


@pytest.fixture
def ean13_image() -> np.ndarray:
    return make_ean13_image()
