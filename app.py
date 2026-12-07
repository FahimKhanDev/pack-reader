"""Gradio demo for Pack Reader.

    python app.py            # http://127.0.0.1:7860
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from pack_reader import config, preprocess
from pack_reader.models import InspectionResult
from pack_reader.pipeline import Inspector
from pack_reader.rules import load_rules

log = logging.getLogger("pack_reader.app")

RULE_SETS = {"factory": config.RULES_DIR / "factory.yaml", "expiry": config.RULES_DIR / "expiry.yaml"}
COLORS = {"green": "#1f9d55", "red": "#d64545", "amber": "#d99a00"}
SAMPLES_DIR = config.ROOT_DIR / "data" / "samples"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

INSPECTOR = Inspector()

CSS = """
.verdict {border-radius: 12px; padding: 18px 22px; color: #fff;}
.verdict .cat {font-size: 2.4rem; font-weight: 700; line-height: 1.1;}
.verdict .why {font-size: 1.05rem; margin-top: 6px; opacity: .95;}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px 16px;}
.card .k {opacity: .7; font-size: .85rem;}
"""


def _category_color(rules_key: str, category: str) -> str:
    colors = load_rules(RULE_SETS[rules_key]).colors
    return COLORS.get(colors.get(category, "amber"), COLORS["amber"])


def _verdict_html(result: InspectionResult, rules_key: str) -> str:
    color = _category_color(rules_key, result.category)
    return (f'<div class="verdict" style="background:{color}"><div class="cat">{html.escape(result.category)}</div>'
            f'<div class="why">{html.escape(result.reason)}</div></div>')


def _product_html(result: InspectionResult) -> str:
    p, bc = result.product, result.barcode
    if not bc.found:
        return '<div class="card"><div class="k">Product</div>No barcode read</div>'
    rows = [("Barcode", f"{bc.text} ({bc.format}, read on '{bc.attempt}' attempt)")]
    if p is None:
        rows.append(("Product", "—"))
    elif p.status == "found":
        rows += [("Product", p.name or "—"), ("Brand", p.brand or "—"), ("Quantity", p.quantity or "—"),
                 ("Source", "Open Food Facts" + (" (cache)" if p.from_cache else ""))]
    elif p.status == "vlm_guess":
        rows += [("Product", f"{p.name or '—'} — unverified VLM guess"), ("Brand", p.brand or "—"),
                 ("Category guess", ", ".join(p.categories) or "—")]
    else:
        rows.append(("Product", {"not_found": "Not in Open Food Facts",
                                 "lookup_unavailable": "Lookup unavailable (offline or network error)"}.get(p.status, p.status)))
    body = "".join(f'<div><span class="k">{html.escape(k)}:</span> {html.escape(str(v))}</div>' for k, v in rows)
    return f'<div class="card">{body}</div>'


def _date_html(result: InspectionResult) -> str:
    d = result.date
    if d is None or d.date is None:
        txt = f"No valid date read. OCR saw: “{html.escape((d.raw_text if d else '')[:120])}”"
        return f'<div class="card"><div class="k">Expiry date</div>{txt}</div>'
    path = "Vision LLM (OCR failed the format check)" if d.source == "vlm" else f"OCR, pass {d.ocr_pass}"
    rows = [("Expiry", d.date.isoformat()), ("Read by", path), ("Label", d.label or "none"),
            ("Printed text", d.raw_text or "—"), ("Confidence", f"{d.confidence:.2f}"),
            ("Format check", "passed" if d.passed_check else "failed")]
    if d.lot_code:
        rows.append(("Lot code", d.lot_code))
    if result.benchmark and result.benchmark.get("vlm"):
        rows.append(("Benchmark: VLM read", result.benchmark["vlm"].get("date") or "—"))
        rows.append(("Benchmark: OCR read", result.benchmark["ocr"].get("date") or "—"))
    body = "".join(f'<div><span class="k">{html.escape(k)}:</span> {html.escape(str(v))}</div>' for k, v in rows)
    return f'<div class="card">{body}</div>'


def _timings_rows(result: InspectionResult) -> list[list]:
    rows = [[stage, f"{ms:.0f}"] for stage, ms in result.timings_ms.items()]
    cost = "—" if result.vlm_cost is None else f"${result.vlm_cost:.5f}"
    rows.append(["VLM calls", str(len([c for c in result.vlm_calls if c.error is None]))])
    rows.append(["VLM cost", cost])
    return rows


def run(front: np.ndarray | None, back: np.ndarray | None, rules_key: str, expected: str, benchmark: bool):
    images = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in (front, back) if img is not None]
    if not images:
        raise gr.Error("Add a photo first.")
    expected_list = [e.strip() for e in (expected or "").replace(";", ",").split(",") if e.strip()]
    result = INSPECTOR.inspect(images, RULE_SETS[rules_key], expected_list, "all" if benchmark else "fallback")
    d = result.date
    drawn = preprocess.annotate(
        images, result.barcode.polygon, result.barcode.image_index, result.barcode.text,
        d.bbox if d else None, d.image_index if d else None,
        d.date.isoformat() if d and d.date else None,
    )
    gallery = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in drawn]
    return (_verdict_html(result, rules_key), _product_html(result), _date_html(result),
            _timings_rows(result), gallery, json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


def _examples() -> list[list]:
    if not SAMPLES_DIR.is_dir():
        return []
    files = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXT)[:4]
    return [[str(p), None, "factory", "", False] for p in files]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Pack Reader") as demo:
        gr.Markdown("# Pack Reader\nBarcode + date-code verification for packaged products. "
                    "OCR first; the vision LLM is only called when the OCR date fails the format check.")
        with gr.Row():
            with gr.Column(scale=1):
                front = gr.Image(label="Photo (front, or the side with the barcode)", sources=["upload", "webcam"], type="numpy")
                back = gr.Image(label="Optional second photo (e.g. back with the date code)", sources=["upload", "webcam"], type="numpy")
                rules_key = gr.Dropdown(choices=list(RULE_SETS), value="factory", label="Rule set")
                expected = gr.Textbox(label="Expected barcode(s) for this run (factory rules)",
                                      placeholder="e.g. 3017620422003, comma-separated")
                benchmark = gr.Checkbox(label="Benchmark mode: also run the vision LLM and compare with OCR")
                go = gr.Button("Inspect", variant="primary")
            with gr.Column(scale=1):
                verdict = gr.HTML()
                with gr.Row():
                    product = gr.HTML()
                    date_card = gr.HTML()
                timings = gr.Dataframe(headers=["stage", "ms / value"], label="Timings (ms) and cost", interactive=False)
                annotated = gr.Gallery(label="Annotated (green: barcode, orange: OCR date)", columns=2, height=420)
                with gr.Accordion("Full JSON result", open=False):
                    raw_json = gr.Code(language="json")
        inputs = [front, back, rules_key, expected, benchmark]
        outputs = [verdict, product, date_card, timings, annotated, raw_json]
        go.click(run, inputs, outputs)
        examples = _examples()
        if examples:
            gr.Examples(examples=examples, inputs=inputs, label="Samples from data/samples/")
        gr.Markdown("Product data © Open Food Facts contributors, ODbL. Not a certified inspection system.")
    return demo


if __name__ == "__main__":
    config.setup_logging()
    log.info("OCR model loaded in %.0f ms", INSPECTOR.warmup())
    build_app().launch(css=CSS)
