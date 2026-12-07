from __future__ import annotations

from datetime import date

import numpy as np

from pack_reader import config, vlm
from pack_reader.vlm import DATE_SCHEMA, PRODUCT_SCHEMA, Usage, VisionLLM, parse_date_response

TODAY = date(2026, 12, 7)


class FakeProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, payload, usage=Usage(1000, 50), error: Exception | None = None):
        self.payload, self.usage, self.error = payload, usage, error
        self.calls = []

    def complete_json(self, images_jpeg, prompt, schema_name, schema):
        self.calls.append((len(images_jpeg), schema_name, schema))
        if self.error:
            raise self.error
        return self.payload, self.usage


IMG = np.full((3000, 2000, 3), 200, np.uint8)


def test_schemas_are_strict():
    for schema in (DATE_SCHEMA, PRODUCT_SCHEMA):
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_date_response_rechecked_by_code():
    good = parse_date_response({"expiry_date": "2027-05-12", "raw_text": "EXP 12/05/27", "label": "EXP",
                                "lot_code": "L1", "readable": True}, TODAY)
    assert good.date == date(2027, 5, 12) and good.passed_check and good.source == "vlm"
    assert good.lot_code == "L1"
    out_of_range = parse_date_response({"expiry_date": "2099-01-01", "raw_text": "", "label": None,
                                        "lot_code": None, "readable": True}, TODAY)
    assert out_of_range.date == date(2099, 1, 1) and not out_of_range.passed_check
    garbage = parse_date_response({"expiry_date": "12/05/27", "raw_text": "", "label": None,
                                   "lot_code": None, "readable": True}, TODAY)
    assert garbage.date is None and not garbage.passed_check


def test_unreadable_response():
    r = parse_date_response({"expiry_date": None, "raw_text": "", "label": None, "lot_code": None,
                             "readable": False}, TODAY)
    assert r.date is None and not r.passed_check
    assert parse_date_response(None, TODAY).date is None


def test_read_date_downscales_and_logs_usage(monkeypatch):
    monkeypatch.setattr(config, "VLM_PRICE_INPUT_PER_1M", 2.0)
    monkeypatch.setattr(config, "VLM_PRICE_OUTPUT_PER_1M", 10.0)
    provider = FakeProvider({"expiry_date": "2027-01-31", "raw_text": "EXP 01/27", "label": "EXP",
                             "lot_code": None, "readable": True})
    result, call = VisionLLM(provider).read_date([IMG, IMG], TODAY)
    assert result.date == date(2027, 1, 31) and result.passed_check
    assert provider.calls[0][0] == 2  # both images sent in one call
    assert call.input_tokens == 1000 and call.output_tokens == 50
    assert call.cost_usd == (1000 * 2.0 + 50 * 10.0) / 1e6
    assert call.latency_ms >= 0


def test_cost_unknown_without_prices(monkeypatch):
    monkeypatch.setattr(config, "VLM_PRICE_INPUT_PER_1M", None)
    monkeypatch.setattr(config, "VLM_PRICE_OUTPUT_PER_1M", None)
    assert vlm.cost_usd(Usage(10, 10)) is None


def test_provider_error_does_not_crash():
    provider = FakeProvider(None, error=RuntimeError("rate limited"))
    result, call = VisionLLM(provider).read_date([IMG], TODAY)
    assert result.date is None and call.error and "rate limited" in call.error


def test_product_guess_is_never_verified():
    provider = FakeProvider({"product_name": "Cola", "brand": "Acme", "category_guess": "soft drink"})
    product, _ = VisionLLM(provider).guess_product([IMG], "123")
    assert product.verified is False and product.status == "vlm_guess"
    assert product.name == "Cola" and product.categories == ["soft drink"]


def test_downscale_for_vlm():
    from pack_reader.preprocess import downscale_for_vlm

    assert max(downscale_for_vlm(IMG).shape[:2]) == config.VLM_MAX_SIDE


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import pytest

    with pytest.raises(vlm.VLMUnavailable):
        vlm.OpenAIProvider(api_key="")
