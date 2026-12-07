"""Pipeline tests with OCR, Open Food Facts and the VLM mocked (no network, no model load)."""

from __future__ import annotations

import json
from datetime import date

import pytest

from pack_reader import datecode, pipeline
from pack_reader.config import RULES_DIR
from pack_reader.models import DateResult, Product, VLMCall
from pack_reader.pipeline import Inspector

TODAY = date(2026, 12, 7)
CODE = "4006381333931"
FACTORY = RULES_DIR / "factory.yaml"
EXPIRY = RULES_DIR / "expiry.yaml"


class FakeLookup:
    def __init__(self, status="found"):
        self.status, self.calls = status, 0

    def lookup(self, barcode):
        self.calls += 1
        if self.status == "found":
            return Product(barcode=barcode, status="found", name="Test", verified=True)
        return Product(barcode=barcode, status=self.status)


class FakeVLM:
    def __init__(self, date_result: DateResult | None = None):
        self.date_result = date_result or DateResult(date=None, source="vlm")
        self.date_calls = self.product_calls = 0

    def read_date(self, images, today=None):
        self.date_calls += 1
        return self.date_result, VLMCall("date", "fake", 5.0, 100, 10, 0.001)

    def guess_product(self, images, barcode):
        self.product_calls += 1
        return Product(barcode=barcode, status="vlm_guess", name="Guess", verified=False), VLMCall(
            "product", "fake", 5.0, 100, 10, 0.002)


def ocr_returns(monkeypatch, result: DateResult):
    monkeypatch.setattr(datecode, "read_date", lambda imgs, today=None: result)


def ok_date(d=date(2027, 5, 12), source="ocr"):
    return DateResult(date=d, raw_text="EXP", label="EXP", confidence=0.9, source=source,
                      ocr_pass=1 if source == "ocr" else None, passed_check=True)


BAD = DateResult(date=None, raw_text="", passed_check=False, ocr_pass=2)


def run(ean13_image, monkeypatch, ocr, vlm=None, lookup=None, mode="fallback", rules=FACTORY, expected=(CODE,)):
    ocr_returns(monkeypatch, ocr)
    insp = Inspector(lookup=lookup or FakeLookup(), vlm=vlm or FakeVLM())
    return insp.inspect(ean13_image, rules, list(expected), mode, today=TODAY), insp


def test_pass_path_no_vlm(ean13_image, monkeypatch):
    vlm = FakeVLM()
    r, _ = run(ean13_image, monkeypatch, ok_date(), vlm=vlm)
    assert r.category == "Pass" and r.date_source == "ocr" and r.ocr_pass == 1
    assert vlm.date_calls == 0 and r.vlm_cost == 0
    assert set(r.timings_ms) == {"barcode", "lookup", "ocr", "vlm", "rules", "total"}
    assert r.product.verified


def test_ocr_fails_escalates_to_vlm(ean13_image, monkeypatch):
    vlm = FakeVLM(ok_date(date(2027, 1, 31), source="vlm"))
    r, _ = run(ean13_image, monkeypatch, BAD, vlm=vlm)
    assert vlm.date_calls == 1
    assert r.category == "Pass" and r.date_source == "vlm" and r.ocr_pass is None
    assert r.vlm_cost == pytest.approx(0.001)


def test_both_fail_manual_check(ean13_image, monkeypatch):
    r, _ = run(ean13_image, monkeypatch, BAD, vlm=FakeVLM())
    assert r.category == "Manual check" and r.reason == "Date code unreadable"


def test_vlm_off(ean13_image, monkeypatch):
    vlm = FakeVLM(ok_date(source="vlm"))
    r, _ = run(ean13_image, monkeypatch, BAD, vlm=vlm, mode="off")
    assert vlm.date_calls == 0 and r.category == "Manual check"


def test_benchmark_mode_runs_vlm_but_keeps_cascade_decision(ean13_image, monkeypatch):
    vlm = FakeVLM(ok_date(date(2028, 1, 1), source="vlm"))
    r, _ = run(ean13_image, monkeypatch, ok_date(), vlm=vlm, mode="all")
    assert vlm.date_calls == 1
    assert r.date_source == "ocr" and r.date.date == date(2027, 5, 12)
    assert r.benchmark["ocr"]["date"] == "2027-05-12" and r.benchmark["vlm"]["date"] == "2028-01-01"


def test_wrong_product(ean13_image, monkeypatch):
    r, _ = run(ean13_image, monkeypatch, ok_date(), expected=("5901234123457",))
    assert r.category == "Reject" and "Wrong product" in r.reason


def test_expired(ean13_image, monkeypatch):
    r, _ = run(ean13_image, monkeypatch, ok_date(date(2026, 1, 1)))
    assert r.category == "Reject" and r.reason == "Expired on 2026-01-01"


def test_unknown_product_gets_unverified_vlm_guess(ean13_image, monkeypatch):
    vlm = FakeVLM()
    r, _ = run(ean13_image, monkeypatch, ok_date(), vlm=vlm, lookup=FakeLookup("not_found"))
    assert vlm.product_calls == 1
    assert r.product.status == "vlm_guess" and r.product.verified is False
    assert r.facts["product_found"] is False


def test_barcode_unreadable(monkeypatch):
    import numpy as np

    blank = np.full((200, 300, 3), 255, np.uint8)
    ocr_returns(monkeypatch, ok_date())
    lookup = FakeLookup()
    r = Inspector(lookup=lookup, vlm=FakeVLM()).inspect(blank, FACTORY, [CODE], today=TODAY)
    assert r.category == "Manual check" and r.reason == "Barcode unreadable"
    assert lookup.calls == 0


def test_expiry_rules(ean13_image, monkeypatch):
    r, _ = run(ean13_image, monkeypatch, ok_date(date(2026, 12, 20)), rules=EXPIRY)
    assert r.category == "Expiring soon"


def test_result_is_json_serialisable(ean13_image, monkeypatch):
    r, _ = run(ean13_image, monkeypatch, ok_date(), mode="all")
    data = json.loads(json.dumps(r.to_dict()))
    assert data["category"] == "Pass"
    assert data["date"]["date"] == "2027-05-12"
    assert data["barcode"]["polygon"]


def test_two_images(ean13_image, monkeypatch):
    import numpy as np

    blank = np.full((200, 300, 3), 255, np.uint8)
    ocr_returns(monkeypatch, ok_date())
    r = Inspector(lookup=FakeLookup(), vlm=FakeVLM()).inspect([blank, ean13_image], FACTORY, [CODE], today=TODAY)
    assert r.barcode.image_index == 1 and r.category == "Pass"


def test_unreadable_image_raises(tmp_path):
    from pack_reader.preprocess import UnreadableImageError

    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(UnreadableImageError):
        Inspector(lookup=FakeLookup(), vlm=FakeVLM()).inspect(bad, FACTORY)


def test_total_cost_unknown_when_price_missing():
    calls = [VLMCall("date", "m", 1.0, 10, 10, None)]
    assert pipeline._total_cost(calls) is None
    assert pipeline._total_cost([]) == 0
