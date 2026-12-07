"""Orchestrates the stages and records per-stage timings.

image(s) → barcode → Open Food Facts lookup (cache) → OCR date → [format check fails] → vision LLM
→ rules → category.

vlm_mode:
  fallback  VLM only when the OCR date fails the format check, or to guess an unknown product
  all       benchmark: also run the VLM date read on every image (the decision still uses the
            OCR→VLM cascade, so categories are comparable); both reads are kept in `benchmark`
  off       never call the VLM
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from . import config, datecode, preprocess
from .barcode import read_barcode_multi
from .lookup import ProductLookup
from .models import DateResult, InspectionResult, Product, VLMCall, to_jsonable
from .rules import RuleSet, build_facts, load_rules
from .vlm import VisionLLM, VLMUnavailable

log = logging.getLogger(__name__)

VLM_MODES = ("fallback", "all", "off")
ImageInput = str | Path | np.ndarray


class _Timer:
    def __init__(self) -> None:
        self.ms: dict[str, float] = {k: 0.0 for k in ("barcode", "lookup", "ocr", "vlm", "rules", "total")}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round(self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000, 1)


def _as_list(images: ImageInput | Sequence[ImageInput]) -> list[ImageInput]:
    if isinstance(images, (str, Path, np.ndarray)):
        return [images]
    return list(images)


class Inspector:
    """Holds the long-lived pieces (OCR reader, cache, VLM client) between inspections."""

    def __init__(self, lookup: ProductLookup | None = None, vlm: VisionLLM | None = None,
                 offline: bool | None = None) -> None:
        self._lookup = lookup
        self._offline = config.OFFLINE if offline is None else offline
        self.vlm = vlm or VisionLLM()
        self._rules_cache: dict[tuple[str, tuple], RuleSet] = {}

    def warmup(self) -> float:
        """Load the OCR model up front so stage timings measure inference, not model loading.
        Returns the load time in ms."""
        start = time.perf_counter()
        datecode.get_reader()
        return round((time.perf_counter() - start) * 1000, 1)

    @property
    def lookup(self) -> ProductLookup:
        if self._lookup is None:
            self._lookup = ProductLookup(offline=self._offline)
        return self._lookup

    def _rules(self, path: str | Path) -> RuleSet:
        key = (str(Path(path).resolve()), ())
        if key not in self._rules_cache:
            self._rules_cache[key] = load_rules(path)
        return self._rules_cache[key]

    def _vlm_date(self, imgs: list[np.ndarray], today: date | None,
                  calls: list[VLMCall]) -> DateResult | None:
        try:
            result, call = self.vlm.read_date(imgs, today)
        except VLMUnavailable as exc:
            log.warning("Vision LLM unavailable: %s", exc)
            calls.append(VLMCall(task="date", model=config.VLM_MODEL, latency_ms=0.0, error=str(exc)))
            return None
        calls.append(call)
        return result

    def inspect(
        self,
        images: ImageInput | Sequence[ImageInput],
        rules_path: str | Path = config.DEFAULT_RULES_PATH,
        expected_barcodes: Sequence[str] | None = None,
        vlm_mode: str = "fallback",
        today: date | None = None,
    ) -> InspectionResult:
        if vlm_mode not in VLM_MODES:
            raise ValueError(f"vlm_mode must be one of {VLM_MODES}")
        timer = _Timer()
        t0 = time.perf_counter()
        imgs = [preprocess.load_image(i) for i in _as_list(images)]
        if not 1 <= len(imgs) <= 2:
            raise ValueError("Pass one image, or two (e.g. front and back of the same package)")
        rules = self._rules(rules_path)
        expected = [e.strip() for e in (expected_barcodes or []) if e and e.strip()] or rules.expected_barcodes
        calls: list[VLMCall] = []

        # 1. Barcode
        with timer.stage("barcode"):
            bc = read_barcode_multi(imgs)

        # 2. Product lookup (+ VLM guess if Open Food Facts doesn't know it)
        product: Product | None = None
        if bc.found and bc.text and bc.text.isdigit():  # only product codes go to Open Food Facts
            with timer.stage("lookup"):
                product = self.lookup.lookup(bc.text)
            if product.status == "not_found" and vlm_mode != "off":
                with timer.stage("vlm"):
                    try:
                        product, call = self.vlm.guess_product(imgs, bc.text)
                        calls.append(call)
                    except VLMUnavailable as exc:
                        log.warning("Vision LLM unavailable for product guess: %s", exc)
                        calls.append(VLMCall(task="product", model=config.VLM_MODEL, latency_ms=0.0, error=str(exc)))

        # 3. OCR date
        with timer.stage("ocr"):
            ocr_date = datecode.read_date(imgs, today)

        # 4. VLM date: fallback when OCR fails the check, or always in benchmark mode
        vlm_date: DateResult | None = None
        if vlm_mode == "all" or (vlm_mode == "fallback" and not ocr_date.passed_check):
            with timer.stage("vlm"):
                vlm_date = self._vlm_date(imgs, today, calls)

        final = _choose_date(ocr_date, vlm_date)

        # 5. Rules
        with timer.stage("rules"):
            facts = build_facts(
                barcode=bc.text if bc.found else None,
                expected=expected,
                product_found=bool(product and product.found),
                expiry=final.date if final else None,
                date_ok=bool(final and final.passed_check),
                today=today,
            )
            context = {
                "barcode": bc.text,
                "expected": ", ".join(expected) if expected else None,
                "expiry_date": final.date.isoformat() if final and final.date else None,
                "product_name": product.name if product else None,
                "date_source": final.source if final else None,
            }
            decision = rules.evaluate(facts, context)

        timer.ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
        benchmark = None
        if vlm_mode == "all":
            benchmark = {"ocr": to_jsonable(ocr_date.__dict__), "vlm": to_jsonable(vlm_date.__dict__) if vlm_date else None}

        return InspectionResult(
            category=decision.category,
            reason=decision.reason,
            rule_id=decision.rule_id,
            barcode=bc,
            product=product,
            date=final,
            date_source=final.source if final and final.date else None,
            ocr_pass=final.ocr_pass if final and final.source == "ocr" else None,
            timings_ms=timer.ms,
            vlm_calls=calls,
            vlm_cost=_total_cost(calls),
            benchmark=benchmark,
            facts=facts,
        )


def _choose_date(ocr: DateResult, vlm: DateResult | None) -> DateResult:
    """OCR→VLM cascade: OCR if it passes the check, else the VLM if it passes, else the best try."""
    if ocr.passed_check:
        return ocr
    if vlm is not None and vlm.passed_check:
        return vlm
    if ocr.date is None and vlm is not None and vlm.date is not None:
        return vlm
    return ocr


def _total_cost(calls: list[VLMCall]) -> float | None:
    """Sum of call costs; None if any successful call has unknown cost (prices not configured)."""
    billed = [c for c in calls if c.error is None]
    if any(c.cost_usd is None for c in billed):
        return None
    return round(sum(c.cost_usd for c in billed), 6)  # type: ignore[misc]


_DEFAULT: Inspector | None = None


def inspect(
    images: ImageInput | Sequence[ImageInput],
    rules_path: str | Path = config.DEFAULT_RULES_PATH,
    expected_barcodes: Sequence[str] | None = None,
    vlm_mode: str = "fallback",
) -> InspectionResult:
    """Module-level convenience wrapper around a shared `Inspector`."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Inspector()
    return _DEFAULT.inspect(images, rules_path, expected_barcodes, vlm_mode)


def result_summary(result: InspectionResult) -> dict[str, Any]:
    """Compact dict for logs and the CLI's human-readable output."""
    d = result.date
    return {
        "category": result.category,
        "reason": result.reason,
        "barcode": result.barcode.text,
        "product": (result.product.name if result.product else None),
        "verified": (result.product.verified if result.product else None),
        "expiry": (d.date.isoformat() if d and d.date else None),
        "date_source": result.date_source,
        "ocr_pass": result.ocr_pass,
        "timings_ms": result.timings_ms,
        "vlm_cost": result.vlm_cost,
    }
