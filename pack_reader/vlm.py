"""Vision LLM fallback with structured JSON output, behind a small provider interface.

Used only when the OCR date fails `passes_format_check`, or to guess the product when the barcode
is not in Open Food Facts (always `verified=False`). `--vlm-all` runs it on every image for
benchmarking. The model's date is re-checked by the same deterministic `passes_format_check`.

Providers: OpenAI (default). Add Gemini by implementing `VLMProvider.complete_json`.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

import numpy as np

from . import config, preprocess
from .datecode import passes_format_check
from .models import DateResult, Product, VLMCall

log = logging.getLogger(__name__)


class VLMUnavailable(RuntimeError):
    """No provider configured (e.g. missing API key) or the call failed."""


# ----------------------------------------------------------------------------- schemas
DATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expiry_date": {"type": ["string", "null"], "description": "Expiry / best-before date as YYYY-MM-DD, or null."},
        "raw_text": {"type": "string", "description": "The date code text exactly as printed."},
        "label": {"type": ["string", "null"], "description": "Printed label before the date, e.g. EXP, BEST BEFORE."},
        "lot_code": {"type": ["string", "null"], "description": "Lot / batch code if printed."},
        "readable": {"type": "boolean", "description": "False if no expiry date can be read."},
    },
    "required": ["expiry_date", "raw_text", "label", "lot_code", "readable"],
    "additionalProperties": False,
}

PRODUCT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "product_name": {"type": ["string", "null"]},
        "brand": {"type": ["string", "null"]},
        "category_guess": {"type": ["string", "null"]},
    },
    "required": ["product_name", "brand", "category_guess"],
    "additionalProperties": False,
}

DATE_PROMPT = (
    "You are reading the printed date code on a packaged product. Find the EXPIRY date "
    "(labels such as EXP, EXPIRY, BB, BBE, BEST BEFORE, USE BY). Never return the manufacturing or "
    "packing date (MFG, MFD, PKD, PROD). Numeric dates are day-first (dd/mm/yyyy) unless the "
    "year comes first. If only month and year are printed, use the last day of that month. "
    "Return expiry_date as YYYY-MM-DD, or null and readable=false if you cannot read it. "
    "Copy the printed date text into raw_text exactly. Do not guess."
)

PRODUCT_PROMPT = (
    "Identify this packaged product from its packaging. Barcode: {barcode}. Return the product "
    "name, the brand and a short category guess (e.g. 'soft drink', 'breakfast cereal'). Use null "
    "for anything you cannot read on the pack."
)


# ----------------------------------------------------------------------------- providers
@dataclass
class Usage:
    input_tokens: int | None
    output_tokens: int | None


class VLMProvider(Protocol):
    name: str
    model: str

    def complete_json(
        self, images_jpeg: Sequence[bytes], prompt: str, schema_name: str, schema: dict[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        ...


class OpenAIProvider:
    """OpenAI Responses API with a strict JSON schema."""

    name = "openai"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise VLMUnavailable("OPENAI_API_KEY is not set")
        from openai import OpenAI  # deferred: only needed when the fallback runs

        self.model = model or config.VLM_MODEL
        self.client = OpenAI(api_key=api_key, timeout=config.VLM_TIMEOUT_S, max_retries=2)

    def complete_json(self, images_jpeg, prompt, schema_name, schema):
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for jpeg in images_jpeg:
            b64 = base64.b64encode(jpeg).decode("ascii")
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}", "detail": "high"})
        resp = self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
        )
        usage = getattr(resp, "usage", None)
        return json.loads(resp.output_text), Usage(
            getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)
        )


def get_provider(name: str | None = None) -> VLMProvider:
    name = (name or config.VLM_PROVIDER).lower()
    if name == "openai":
        return OpenAIProvider()
    if name == "gemini":
        raise VLMUnavailable("Gemini provider not implemented yet: add a class with complete_json()")
    raise VLMUnavailable(f"Unknown VLM provider {name!r}")


# ----------------------------------------------------------------------------- cost
def cost_usd(usage: Usage) -> float | None:
    """Cost from per-token prices in env/config. None if prices or token counts are missing."""
    p_in, p_out = config.VLM_PRICE_INPUT_PER_1M, config.VLM_PRICE_OUTPUT_PER_1M
    if p_in is None or p_out is None or usage.input_tokens is None or usage.output_tokens is None:
        return None
    return (usage.input_tokens * p_in + usage.output_tokens * p_out) / 1_000_000


# ----------------------------------------------------------------------------- tasks
class VisionLLM:
    def __init__(self, provider: VLMProvider | None = None) -> None:
        self._provider = provider

    @property
    def provider(self) -> VLMProvider:
        if self._provider is None:
            self._provider = get_provider()
        return self._provider

    def _call(self, task: str, images: Sequence[np.ndarray], prompt: str, schema_name: str,
              schema: dict[str, Any]) -> tuple[dict[str, Any] | None, VLMCall]:
        jpegs = [preprocess.encode_jpeg(preprocess.downscale_for_vlm(img)) for img in images]
        provider = self.provider
        start = time.perf_counter()
        try:
            data, usage = provider.complete_json(jpegs, prompt, schema_name, schema)
            error = None
        except Exception as exc:  # network, auth, schema, rate limit: report, don't crash
            log.warning("VLM %s call failed: %s", task, exc)
            data, usage, error = None, Usage(None, None), f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000
        call = VLMCall(task=task, model=provider.model, latency_ms=round(latency_ms, 1),
                       input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                       cost_usd=cost_usd(usage), error=error)
        log.info("VLM %s: %.0f ms, tokens in=%s out=%s, cost=%s",
                 task, latency_ms, usage.input_tokens, usage.output_tokens, call.cost_usd)
        return data, call

    def read_date(self, images: Sequence[np.ndarray], today: date | None = None) -> tuple[DateResult, VLMCall]:
        data, call = self._call("date", images, DATE_PROMPT, "date_code", DATE_SCHEMA)
        return parse_date_response(data, today), call

    def guess_product(self, images: Sequence[np.ndarray], barcode: str | None) -> tuple[Product, VLMCall]:
        prompt = PRODUCT_PROMPT.format(barcode=barcode or "unknown")
        data, call = self._call("product", images, prompt, "product_guess", PRODUCT_SCHEMA)
        data = data or {}
        product = Product(
            barcode=barcode or "",
            status="vlm_guess",
            name=data.get("product_name"),
            brand=data.get("brand"),
            categories=[data["category_guess"]] if data.get("category_guess") else [],
            verified=False,  # never trusted like Open Food Facts data
        )
        return product, call


def parse_date_response(data: dict[str, Any] | None, today: date | None = None) -> DateResult:
    """Turn the model's JSON into a DateResult and re-check it with deterministic code."""
    if not data:
        return DateResult(date=None, source="vlm", passed_check=False)
    parsed: date | None = None
    raw_date = data.get("expiry_date")
    if raw_date and data.get("readable", True):
        try:
            parsed = date.fromisoformat(str(raw_date)[:10])
        except ValueError:
            log.info("VLM returned a non-ISO date %r", raw_date)
    return DateResult(
        date=parsed,
        raw_text=str(data.get("raw_text") or ""),
        label=data.get("label"),
        confidence=1.0 if parsed else 0.0,  # the model gives no calibrated confidence
        source="vlm",
        passed_check=passes_format_check(parsed, today),
        lot_code=data.get("lot_code"),
    )
