"""Result dataclasses shared by every stage. All are JSON-serialisable via `to_dict()`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

Point = tuple[int, int]


@dataclass
class BarcodeResult:
    found: bool
    text: str | None = None
    format: str | None = None
    attempt: str | None = None          # raw | clahe | upscale | sharpen
    polygon: list[Point] | None = None  # in the coordinates of the original image
    image_index: int | None = None      # which input image it came from
    candidates: list[str] = field(default_factory=list)


@dataclass
class Product:
    barcode: str
    status: str                          # found | not_found | lookup_unavailable | vlm_guess
    name: str | None = None
    brand: str | None = None
    categories: list[str] = field(default_factory=list)
    quantity: str | None = None
    verified: bool = False               # True only for Open Food Facts data
    from_cache: bool = False

    @property
    def found(self) -> bool:
        return self.status == "found"


@dataclass
class DateResult:
    date: date | None
    raw_text: str = ""
    label: str | None = None             # EXP, BEST BEFORE, ... or None if unlabelled
    confidence: float = 0.0
    source: str = "ocr"                  # ocr | vlm
    ocr_pass: int | None = None          # 1 = plain, 2 = threshold + morphology
    passed_check: bool = False
    bbox: list[Point] | None = None
    image_index: int | None = None
    lot_code: str | None = None


@dataclass
class VLMCall:
    task: str                            # date | product
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None        # None when prices are not configured
    error: str | None = None


@dataclass
class InspectionResult:
    category: str
    reason: str
    rule_id: str | None
    barcode: BarcodeResult
    product: Product | None
    date: DateResult | None
    date_source: str | None              # ocr | vlm | None
    ocr_pass: int | None
    timings_ms: dict[str, float]
    vlm_calls: list[VLMCall] = field(default_factory=list)
    vlm_cost: float | None = None
    benchmark: dict[str, Any] | None = None  # filled by --vlm-all (OCR vs VLM side by side)
    facts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


def to_jsonable(value: Any) -> Any:
    """Recursively convert dates and tuples so `json.dumps` works."""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value
