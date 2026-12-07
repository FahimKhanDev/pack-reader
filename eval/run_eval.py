"""Pack Reader evaluation: three parts, measured numbers only.

Part 1  barcode read rate on a fixed-seed sample of the DEAL KAIST EAN-13 dataset (public)
Part 2  expiry-date exact match on ExpDate Products-Real (public): OCR, VLM, OCR→VLM cascade
Part 3  end-to-end categories on your own photos (eval/ground_truth.csv, split=test)

Writes eval/results.json, eval/results.md and eval/failures.csv, and (with --update-readme)
refreshes the README results table from results.json. Nothing is estimated: a number that was
not measured is reported as "—".

    python -I eval/run_eval.py                      # all parts
    python -I eval/run_eval.py --parts 1 2 --no-vlm
    python -I eval/run_eval.py --update-readme      # only re-render README from results.json

Per-image results for part 2 are cached in eval/runs/ (git-ignored) so an interrupted run resumes
and VLM calls are not paid for twice; --fresh ignores the cache.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # `python -I` drops the script dir from sys.path

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from pack_reader import barcode, config, datecode, preprocess  # noqa: E402
from pack_reader.datecode import MONTHS  # noqa: E402

log = logging.getLogger("eval")

EVAL_DIR = ROOT / "eval"
RUNS_DIR = EVAL_DIR / "runs"
RESULTS_JSON = EVAL_DIR / "results.json"
RESULTS_MD = EVAL_DIR / "results.md"
FAILURES_CSV = EVAL_DIR / "failures.csv"
README = ROOT / "README.md"
MD_FAILURES_PER_PART = 25


# ============================================================================ helpers
def latency(values: list[float]) -> dict[str, float | None]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "median_ms": None, "p90_ms": None}
    return {"n": len(vals), "median_ms": round(float(np.median(vals)), 1),
            "p90_ms": round(float(np.percentile(vals, 90)), 1)}


def ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def per_1000(total: float | None, n: int) -> float | None:
    return round(total / n * 1000, 4) if total is not None and n else None


class JsonlCache:
    """Append-only per-item results so long runs can resume."""

    def __init__(self, path: Path, fresh: bool) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and path.exists():
            path.unlink()
        self.items: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.items[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.items.get(key)

    def put(self, key: str, rec: dict) -> dict:
        rec = {"key": key, **rec}
        self.items[key] = rec
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def set_prices(cfg: dict) -> dict:
    prices = cfg.get("vlm_prices") or {}
    if config.VLM_PRICE_INPUT_PER_1M is None and prices.get("input_per_1m_usd") is not None:
        config.VLM_PRICE_INPUT_PER_1M = float(prices["input_per_1m_usd"])
    if config.VLM_PRICE_OUTPUT_PER_1M is None and prices.get("output_per_1m_usd") is not None:
        config.VLM_PRICE_OUTPUT_PER_1M = float(prices["output_per_1m_usd"])
    return {"model": config.VLM_MODEL, "input_per_1m_usd": config.VLM_PRICE_INPUT_PER_1M,
            "output_per_1m_usd": config.VLM_PRICE_OUTPUT_PER_1M, "source": prices.get("source"),
            "checked": str(prices.get("checked")) if prices.get("checked") else None}


def vlm_usage_summary(records: list[dict]) -> dict[str, Any]:
    ok = [r for r in records if not r.get("error")]
    costs = [r.get("cost_usd") for r in ok]
    total_cost = None if any(c is None for c in costs) else sum(costs)
    tin = [r["input_tokens"] for r in ok if r.get("input_tokens") is not None]
    tout = [r["output_tokens"] for r in ok if r.get("output_tokens") is not None]
    return {
        "calls": len(records), "errors": len(records) - len(ok),
        "latency": latency([r["ms"] for r in ok]),
        "input_tokens_per_call_mean": round(float(np.mean(tin)), 1) if tin else None,
        "output_tokens_per_call_mean": round(float(np.mean(tout)), 1) if tout else None,
        "cost_per_1000_calls_usd": per_1000(total_cost, len(ok)) if ok else None,
    }


# ============================================================================ part 1
def part1(cfg: dict, seed: int, limit: int | None) -> tuple[dict, list[dict]]:
    pcfg = cfg["part1"]
    dirs = [ROOT / d for d in pcfg["dataset_dirs"]]
    files = sorted(p for d in dirs for p in d.glob("*.jpg") if p.name[:13].isdigit())
    if not files:
        return {"status": f"dataset not found in {pcfg['dataset_dirs']} (run scripts/download_datasets.py)"}, []
    n = min(int(pcfg.get("sample_size") or len(files)), len(files))
    sample = random.Random(seed).sample(files, n)
    if limit:
        sample = sample[:limit]
    log.info("Part 1: %d of %d images", len(sample), len(files))

    rows, failures = [], []
    for i, path in enumerate(sample, 1):
        truth = path.name[:13]
        img = preprocess.load_image(path)
        t0 = time.perf_counter()
        res = barcode.read_barcode(img)
        ms = (time.perf_counter() - t0) * 1000
        status = "correct" if res.text == truth else ("misread" if res.found else "not_decoded")
        rows.append({"file": f"{path.parent.name}/{path.name}", "truth": truth, "got": res.text, "attempt": res.attempt,
                     "status": status, "ms": ms, "shape": list(img.shape[:2])})
        if status != "correct":
            failures.append({"part": 1, "file": f"{path.parent.name}/{path.name}", "expected": truth, "got": res.text or "",
                             "reason": "decoded a different code" if res.found else "no barcode decoded"})
        if i % 50 == 0:
            log.info("Part 1: %d/%d", i, len(sample))

    correct = [r for r in rows if r["status"] == "correct"]
    result = {
        "dataset": "DEAL KAIST Lab EAN-13 barcode dataset (Do & Kim, arXiv:2102.07354), barcode_bb/{rec,single_test}",
        "dataset_size": len(files), "sample_size": len(rows), "seed": seed,
        "read_rate": ratio(len(correct), len(rows)),
        "correct": len(correct),
        "misread": sum(r["status"] == "misread" for r in rows),
        "not_decoded": sum(r["status"] == "not_decoded" for r in rows),
        "successful_attempt": dict(Counter(r["attempt"] for r in correct)),
        "latency_barcode": latency([r["ms"] for r in rows]),
        "image_long_side_median_px": int(np.median([max(r["shape"]) for r in rows])) if rows else None,
    }
    return result, failures


# ============================================================================ part 2
def gt_date(components: dict[str, str]) -> date | None:
    """Ground truth from the dataset's own day/month/year components (not our parser)."""
    y, m, d = components.get("year"), components.get("month"), components.get("day")
    if not y or not m:
        return None
    y_digits = "".join(ch for ch in y if ch.isdigit())
    if len(y_digits) not in (2, 4):
        return None
    year = int(y_digits) + (2000 if len(y_digits) == 2 else 0)
    m = m.strip().upper().rstrip(".")
    month = int(m) if m.isdigit() else MONTHS.get(m)
    if not month or not 1 <= month <= 12:
        return None
    try:
        if d and d.strip().isdigit():
            return date(year, month, int(d))
        return datecode._end_of_month(year, month)  # month-only → last day, same convention as the parser
    except ValueError:
        return None


def load_expdate(ds: Path) -> tuple[list[tuple[str, date]], list[str]]:
    ann = json.loads((ds / "annotations.json").read_text(encoding="utf-8"))
    scorable, unscorable = [], []
    for name, item in sorted(ann.items()):
        exps = [a for a in item.get("ann", []) if a.get("cls") == "exp"]
        if not exps:
            unscorable.append(name)
            continue
        comps = {c["cls"]: c.get("transcription", "") for c in exps[0].get("dmy_ann", [])}
        truth = gt_date(comps)
        (scorable.append((name, truth)) if truth else unscorable.append(name))
    return scorable, unscorable


def _date_record(res, ms: float) -> dict:
    return {"date": res.date.isoformat() if res.date else None, "passed_check": res.passed_check,
            "ocr_pass": res.ocr_pass, "label": res.label, "confidence": res.confidence,
            "raw_text": (res.raw_text or "")[:200], "ms": ms}


def _failure_reason(rec: dict) -> str:
    if rec.get("error"):
        return f"VLM error: {rec['error'][:80]}"
    if rec["date"] is None:
        return f"no date read (text: {rec.get('raw_text', '')[:60]!r})"
    if not rec["passed_check"]:
        return f"failed format check (read {rec['date']})"
    return f"wrong date (raw: {rec.get('raw_text', '')[:60]!r})"


def _init_ocr_worker(threads: int) -> None:
    import warnings

    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(threads)
    logging.getLogger("pack_reader").setLevel(logging.WARNING)
    datecode.get_reader()


def _ocr_one(path: str, today_iso: str) -> dict:
    img = preprocess.load_image(path)
    t0 = time.perf_counter()
    res = datecode.read_date([img], date.fromisoformat(today_iso))
    return _date_record(res, (time.perf_counter() - t0) * 1000)


def _run_vlm(vlm_set: list[tuple[str, date]], ds: Path, today: date, fresh: bool, out: dict[str, dict]) -> None:
    from pack_reader.vlm import VisionLLM

    llm = VisionLLM()
    cache = JsonlCache(RUNS_DIR / f"part2_vlm_{config.VLM_MODEL}.jsonl", fresh)
    for i, (name, _) in enumerate(vlm_set, 1):
        rec = cache.get(name)
        if rec is None:
            img = preprocess.load_image(ds / "images" / name)
            res, call = llm.read_date([img], today)
            rec = cache.put(name, {**_date_record(res, call.latency_ms), "error": call.error,
                                   "input_tokens": call.input_tokens, "output_tokens": call.output_tokens,
                                   "cost_usd": call.cost_usd})
        out[name] = rec
        if i % 10 == 0:
            log.info("Part 2 VLM: %d/%d", i, len(vlm_set))


def part2(cfg: dict, seed: int, use_vlm: bool, fresh: bool, limit: int | None,
          workers: int = 1, threads: int = 4) -> tuple[dict, list[dict]]:
    pcfg = cfg["part2"]
    ds = ROOT / pcfg["dataset_dir"]
    if not (ds / "annotations.json").exists():
        return {"status": f"dataset not found in {pcfg['dataset_dir']} (run scripts/download_datasets.py)"}, []
    today = date.fromisoformat(str(pcfg["reference_date"]))
    scorable, unscorable = load_expdate(ds)
    rng = random.Random(seed)
    ocr_n = pcfg.get("ocr_sample_size")
    ocr_set = rng.sample(scorable, min(int(ocr_n), len(scorable))) if ocr_n else list(scorable)
    vlm_n = min(int(pcfg.get("vlm_sample_size") or 0), len(ocr_set))
    vlm_set = random.Random(seed + 1).sample(ocr_set, vlm_n) if use_vlm and vlm_n else []
    if limit:
        ocr_set = ocr_set[:limit]
        vlm_set = [x for x in vlm_set if x in ocr_set][:limit]
    truth = dict(scorable)
    log.info("Part 2: %d scorable (%d unscorable), OCR on %d, VLM on %d",
             len(scorable), len(unscorable), len(ocr_set), len(vlm_set))

    # --- VLM on the subset, in a background thread (network-bound) while OCR uses the CPU
    import threading

    vlm: dict[str, dict] = {}
    vlm_thread = None
    if vlm_set:
        vlm_thread = threading.Thread(target=_run_vlm, args=(vlm_set, ds, today, fresh, vlm), daemon=True)
        vlm_thread.start()

    # --- OCR on the whole (sampled) set
    ocr_cache = JsonlCache(RUNS_DIR / "part2_ocr.jsonl", fresh)
    todo = [name for name, _ in ocr_set if ocr_cache.get(name) is None]
    log.info("Part 2 OCR: %d cached, %d to run with %d worker(s)", len(ocr_set) - len(todo), len(todo), workers)
    if workers > 1 and todo:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(workers, initializer=_init_ocr_worker, initargs=(threads,)) as pool:
            futures = {pool.submit(_ocr_one, str(ds / "images" / n), today.isoformat()): n for n in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                ocr_cache.put(futures[fut], {**fut.result(), "workers": workers})
                if i % 25 == 0:
                    log.info("Part 2 OCR: %d/%d", i, len(todo))
    elif todo:
        datecode.get_reader()
        for i, name in enumerate(todo, 1):
            ocr_cache.put(name, {**_ocr_one(str(ds / "images" / name), today.isoformat()), "workers": 1})
            if i % 25 == 0:
                log.info("Part 2 OCR: %d/%d", i, len(todo))
    ocr: dict[str, dict] = {name: ocr_cache.get(name) for name, _ in ocr_set}  # type: ignore[misc]

    if vlm_thread is not None:
        vlm_thread.join()
        if len(vlm) < len(vlm_set):
            log.warning("VLM finished %d of %d images", len(vlm), len(vlm_set))
            vlm_set = [x for x in vlm_set if x[0] in vlm]

    def is_correct(rec: dict | None, name: str) -> bool:
        return bool(rec and rec.get("date") == truth[name].isoformat())

    failures: list[dict] = []
    ocr_correct = [n for n in ocr if is_correct(ocr[n], n)]
    accepted = [n for n in ocr if ocr[n]["passed_check"]]
    for n, rec in ocr.items():
        if not is_correct(rec, n):
            failures.append({"part": "2-ocr", "file": n, "expected": truth[n].isoformat(),
                             "got": rec["date"] or "", "reason": _failure_reason(rec)})
    result: dict[str, Any] = {
        "dataset": "ExpDate Products-Real, evaluation split (Seker & Ahn, ESWA 2022)",
        "dataset_size": len(scorable) + len(unscorable),
        "scorable": len(scorable), "unscorable_no_year": len(unscorable),
        "reference_date": today.isoformat(), "seed": seed,
        "ocr": {
            "n": len(ocr), "exact_match": ratio(len(ocr_correct), len(ocr)), "correct": len(ocr_correct),
            "passed_format_check": ratio(len(accepted), len(ocr)),
            "exact_match_when_check_passed": ratio(sum(is_correct(ocr[n], n) for n in accepted), len(accepted)),
            "correct_by_pass": dict(Counter(str(ocr[n]["ocr_pass"]) for n in ocr_correct)),
            "latency_ocr": latency([r["ms"] for r in ocr.values()]),
            "latency_measured_with_workers": sorted({r.get("workers", 1) for r in ocr.values()}),
        },
    }

    if vlm:
        sub = list(vlm)
        cascade: dict[str, dict] = {}
        escalated = []
        for n in sub:
            o, v = ocr[n], vlm[n]
            if o["passed_check"]:
                cascade[n] = o
            else:
                escalated.append(n)
                cascade[n] = v if (v["passed_check"] or (o["date"] is None and v["date"])) else o
        for n in sub:
            if not is_correct(vlm[n], n):
                failures.append({"part": "2-vlm", "file": n, "expected": truth[n].isoformat(),
                                 "got": vlm[n]["date"] or "", "reason": _failure_reason(vlm[n])})
            if not is_correct(cascade[n], n):
                failures.append({"part": "2-cascade", "file": n, "expected": truth[n].isoformat(),
                                 "got": cascade[n]["date"] or "", "reason": _failure_reason(cascade[n])})
        esc_records = [vlm[n] for n in escalated]
        esc_costs = [r.get("cost_usd") for r in esc_records if not r.get("error")]
        esc_total = None if any(c is None for c in esc_costs) else sum(esc_costs)
        result["vlm"] = {
            "n": len(sub), "exact_match": ratio(sum(is_correct(vlm[n], n) for n in sub), len(sub)),
            "correct": sum(is_correct(vlm[n], n) for n in sub),
            "ocr_exact_match_same_subset": ratio(sum(is_correct(ocr[n], n) for n in sub), len(sub)),
            **vlm_usage_summary(list(vlm.values())),
        }
        result["cascade"] = {
            "n": len(sub), "exact_match": ratio(sum(is_correct(cascade[n], n) for n in sub), len(sub)),
            "correct": sum(is_correct(cascade[n], n) for n in sub),
            "escalated_to_vlm": ratio(len(escalated), len(sub)),
            "vlm_cost_per_1000_images_usd": per_1000(esc_total, len(sub)),
            "latency_total": latency([ocr[n]["ms"] + (vlm[n]["ms"] if n in escalated else 0) for n in sub]),
        }
    else:
        result["vlm"] = {"status": "not run (--no-vlm or vlm_sample_size 0)"}
        result["cascade"] = {"status": "not run"}
    return result, failures


# ============================================================================ part 3
def part3(cfg: dict, use_vlm: bool) -> tuple[dict, list[dict]]:
    from pack_reader.pipeline import Inspector

    pcfg = cfg["part3"]
    gt_path, photos = ROOT / pcfg["ground_truth"], ROOT / pcfg["photos_dir"]
    with gt_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    split = pcfg.get("split", "test")
    total_rows = len(rows)
    rows = [r for r in rows if (r.get("split") or "").strip() == split]
    ready, missing = [], []
    for r in rows:
        paths = [photos / p.strip() for p in r["image_files"].split(";") if p.strip()]
        (ready.append((r, paths)) if paths and all(p.exists() for p in paths) else missing.append(r["package_id"]))
    base = {"dataset": "Own photos (eval/ground_truth.csv)", "packages_in_csv": total_rows,
            "split": split, "packages_in_split": len(rows), "missing_photos": missing}
    if not ready:
        return {**base, "status": "no photos yet: add them to data/photos/ and rows to eval/ground_truth.csv",
                "n": 0}, []

    today = date.fromisoformat(str(pcfg["today"])) if pcfg.get("today") else None
    expected = [str(b) for b in (pcfg.get("expected_barcodes") or [])] or None
    insp = Inspector()
    insp.warmup()
    mode = pcfg.get("vlm_mode", "fallback") if use_vlm else "off"
    results, failures = [], []
    for r, paths in ready:
        res = insp.inspect(paths, ROOT / pcfg["rules"], expected, mode, today=today)
        exp_cat = r["expected_category"].strip()
        got_date = res.date.date.isoformat() if res.date and res.date.date else ""
        results.append({"id": r["package_id"], "expected": exp_cat, "got": res.category,
                        "barcode_truth": r.get("barcode", "").strip(), "barcode_got": res.barcode.text or "",
                        "date_truth": r.get("expiry_date", "").strip(), "date_got": got_date,
                        "product_found": bool(res.product and res.product.found),
                        "escalated": any(c.task == "date" for c in res.vlm_calls),
                        "timings": res.timings_ms, "vlm_cost": res.vlm_cost})
        if res.category != exp_cat:
            failures.append({"part": 3, "file": r["image_files"], "expected": exp_cat, "got": res.category,
                             "reason": res.reason})

    n = len(results)
    labels = sorted({x["expected"] for x in results} | {x["got"] for x in results})
    matrix = {e: {g: sum(1 for x in results if x["expected"] == e and x["got"] == g) for g in labels} for e in labels}
    read = [x for x in results if x["barcode_got"]]
    with_bc_truth = [x for x in results if x["barcode_truth"]]
    with_date_truth = [x for x in results if x["date_truth"]]
    costs = [x["vlm_cost"] for x in results]
    total_cost = None if any(c is None for c in costs) else sum(costs)
    stages = ("barcode", "lookup", "ocr", "vlm", "rules", "total")
    return {
        **base, "n": n, "rules": pcfg["rules"], "vlm_mode": mode,
        "category_accuracy": ratio(sum(x["expected"] == x["got"] for x in results), n),
        "confusion_matrix": {"labels": labels, "rows_expected_cols_got": matrix},
        "barcode_read_rate": ratio(len(read), n),
        "barcode_accuracy": ratio(sum(x["barcode_got"] == x["barcode_truth"] for x in with_bc_truth), len(with_bc_truth)),
        "date_accuracy": ratio(sum(x["date_got"] == x["date_truth"] for x in with_date_truth), len(with_date_truth)),
        "off_hit_rate": ratio(sum(x["product_found"] for x in read), len(read)),
        "escalated_to_vlm": ratio(sum(x["escalated"] for x in results), n),
        "latency": {s: latency([x["timings"].get(s) for x in results]) for s in stages},
        "vlm_cost_per_1000_packages_usd": per_1000(total_cost, n),
    }, failures


# ============================================================================ reporting
def fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def fmt_ms(v: float | None) -> str:
    return "—" if v is None else f"{v:,.0f} ms"


def fmt_usd(v: float | None) -> str:
    return "—" if v is None else f"${v:,.4f}"


def render_markdown(results: dict) -> str:
    out = ["# Evaluation results", "",
           f"Generated by `eval/run_eval.py` on {results.get('generated_at', '—')}. "
           "Every number below was measured by that script; anything not measured is “—”.", ""]
    p1 = results.get("part1") or {}
    out += ["## Part 1: barcode reading (public)", ""]
    if "read_rate" in p1:
        att = ", ".join(f"{k}: {v}" for k, v in sorted(p1["successful_attempt"].items())) or "—"
        lat = p1["latency_barcode"]
        out += [f"Dataset: {p1['dataset']}. Random sample of **{p1['sample_size']}** of {p1['dataset_size']} "
                f"images (seed {p1['seed']}). Median image long side: {p1['image_long_side_median_px']} px.", "",
                "| Metric | Value |", "|---|---|",
                f"| Read rate (decoded == ground truth) | {fmt_pct(p1['read_rate'])} ({p1['correct']}/{p1['sample_size']}) |",
                f"| Misread (decoded a different code) | {p1['misread']} |",
                f"| Not decoded | {p1['not_decoded']} |",
                f"| Successful attempt (raw / clahe / upscale / sharpen) | {att} |",
                f"| Barcode stage latency, median / p90 | {fmt_ms(lat['median_ms'])} / {fmt_ms(lat['p90_ms'])} |", ""]
    else:
        out += [f"Not run: {p1.get('status', 'not run')}", ""]

    p2 = results.get("part2") or {}
    out += ["## Part 2: date-code reading, OCR vs vision LLM (public)", ""]
    if "ocr" in p2:
        o, v, c = p2["ocr"], p2.get("vlm", {}), p2.get("cascade", {})
        out += [f"Dataset: {p2['dataset']}: {p2['dataset_size']} test images, {p2['scorable']} with a full "
                f"ground-truth date ({p2['unscorable_no_year']} have no year and are excluded). Metric: exact "
                f"date match after normalising both sides to YYYY-MM-DD (month-only → last day). Format check "
                f"evaluated as of {p2['reference_date']} (around when the photos were taken).", "",
                "| Path | Images | Exact match | Latency median / p90 | VLM cost / 1,000 images |",
                "|---|---|---|---|---|",
                f"| OCR only (EasyOCR, passes 1+2) | {o['n']} | {fmt_pct(o['exact_match'])} | "
                f"{fmt_ms(o['latency_ocr']['median_ms'])} / {fmt_ms(o['latency_ocr']['p90_ms'])} | $0 |"]
        if "exact_match" in v:
            out += [f"| VLM only ({results.get('vlm_prices', {}).get('model', '—')}) | {v['n']} | {fmt_pct(v['exact_match'])} | "
                    f"{fmt_ms(v['latency']['median_ms'])} / {fmt_ms(v['latency']['p90_ms'])} | {fmt_usd(v['cost_per_1000_calls_usd'])} |",
                    f"| OCR on the same VLM subset | {v['n']} | {fmt_pct(v['ocr_exact_match_same_subset'])} | — | $0 |",
                    f"| OCR → VLM cascade | {c['n']} | {fmt_pct(c['exact_match'])} | "
                    f"{fmt_ms(c['latency_total']['median_ms'])} / {fmt_ms(c['latency_total']['p90_ms'])} | {fmt_usd(c['vlm_cost_per_1000_images_usd'])} |"]
        workers = o.get("latency_measured_with_workers") or [1]
        if max(workers) > 1:
            out += ["", f"OCR latency was measured with {max(workers)} OCR processes running in parallel on one "
                    "CPU, so it is higher than for a single request (see part 3 for single-request timings)."]
        out += ["", "| OCR detail | Value |", "|---|---|",
                f"| OCR result passed the format check | {fmt_pct(o['passed_format_check'])} |",
                f"| Exact match when the check passed | {fmt_pct(o['exact_match_when_check_passed'])} |",
                f"| Correct reads by OCR pass (1 = plain, 2 = threshold + closing) | "
                f"{', '.join(f'pass {k}: {n}' for k, n in sorted(o['correct_by_pass'].items())) or '—'} |"]
        if "escalated_to_vlm" in c:
            out += [f"| Cascade: escalated to the VLM | {fmt_pct(c['escalated_to_vlm'])} |",
                    f"| VLM calls with errors | {v['errors']} |",
                    f"| VLM tokens per call, mean in / out | {v['input_tokens_per_call_mean'] or '—'} / {v['output_tokens_per_call_mean'] or '—'} |"]
        out += [""]
    else:
        out += [f"Not run: {p2.get('status', 'not run')}", ""]

    p3 = results.get("part3") or {}
    out += ["## Part 3: end-to-end categories (own photos)", ""]
    if p3.get("n"):
        lat = p3["latency"]
        out += [f"{p3['n']} packages in split `{p3['split']}` ({p3['packages_in_csv']} rows in the CSV), "
                f"rules `{p3['rules']}`, VLM mode `{p3['vlm_mode']}`.", "",
                "| Metric | Value |", "|---|---|",
                f"| Category accuracy | {fmt_pct(p3['category_accuracy'])} |",
                f"| Barcode read rate | {fmt_pct(p3['barcode_read_rate'])} |",
                f"| Open Food Facts hit rate (of barcodes read) | {fmt_pct(p3['off_hit_rate'])} |",
                f"| Expiry date accuracy | {fmt_pct(p3['date_accuracy'])} |",
                f"| Escalated to the VLM | {fmt_pct(p3['escalated_to_vlm'])} |",
                f"| VLM cost / 1,000 packages | {fmt_usd(p3['vlm_cost_per_1000_packages_usd'])} |", "",
                "| Stage | Median | p90 |", "|---|---|---|"]
        out += [f"| {s} | {fmt_ms(v['median_ms'])} | {fmt_ms(v['p90_ms'])} |" for s, v in lat.items()]
        labels = p3["confusion_matrix"]["labels"]
        m = p3["confusion_matrix"]["rows_expected_cols_got"]
        out += ["", "Confusion matrix (rows: expected, columns: got)", "",
                "| expected \\ got | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        out += [f"| {e} | " + " | ".join(str(m[e][g]) for g in labels) + " |" for e in labels]
        out += [""]
    else:
        out += [f"Not run: {p3.get('status', 'not run')}", ""]

    fails = results.get("failures", [])
    out += ["## Failures", "", f"Full list: `eval/failures.csv` ({len(fails)} rows). First "
            f"{MD_FAILURES_PER_PART} per part:", "", "| Part | File | Expected | Got | Reason |", "|---|---|---|---|---|"]
    shown: Counter = Counter()
    for f in fails:
        if shown[f["part"]] < MD_FAILURES_PER_PART:
            shown[f["part"]] += 1
            reason = str(f["reason"]).replace("|", "/")
            out.append(f"| {f['part']} | {f['file']} | {f['expected']} | {f['got'] or '—'} | {reason} |")
    return "\n".join(out) + "\n"


README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


def readme_table(results: dict) -> str:
    """README results table, rendered only from results.json values."""
    p1, p2, p3 = results.get("part1") or {}, results.get("part2") or {}, results.get("part3") or {}
    o, v, c = p2.get("ocr") or {}, p2.get("vlm") or {}, p2.get("cascade") or {}
    workers = max(o.get("latency_measured_with_workers") or [1])
    load_note = f", {workers} OCR processes in parallel" if workers > 1 else ""
    rows = [
        "| Part | Data | Sample | Result |", "|---|---|---|---|",
        f"| 1. Barcode read rate | DEAL KAIST EAN-13 (public) | {p1.get('sample_size', '—')} images | "
        f"{fmt_pct(p1.get('read_rate'))} (median {fmt_ms((p1.get('latency_barcode') or {}).get('median_ms'))}) |",
        f"| 2. Date exact match, OCR only | ExpDate Products-Real test (public) | {o.get('n', '—')} images | "
        f"{fmt_pct(o.get('exact_match'))} (median {fmt_ms((o.get('latency_ocr') or {}).get('median_ms'))}{load_note}) |",
        f"| 2. Date exact match, VLM only | same, random subset | {v.get('n', '—')} images | {fmt_pct(v.get('exact_match'))} |",
        f"| 2. Date exact match, OCR → VLM cascade | same subset | {c.get('n', '—')} images | "
        f"{fmt_pct(c.get('exact_match'))}, {fmt_pct(c.get('escalated_to_vlm'))} escalated, "
        f"{fmt_usd(c.get('vlm_cost_per_1000_images_usd'))} VLM cost / 1,000 images |",
        f"| 3. Category accuracy | Own photos, split `{p3.get('split', 'test')}` | "
        f"{p3.get('n') or '—'} packages ({p3.get('packages_in_csv', '—')} in CSV) | "
        f"{fmt_pct(p3.get('category_accuracy'))}; OFF hit rate {fmt_pct(p3.get('off_hit_rate'))}; "
        f"{fmt_pct(p3.get('escalated_to_vlm'))} escalated |",
    ]
    return "\n".join(rows)


def update_readme(results: dict) -> None:
    if not README.exists():
        return
    text = README.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        log.warning("README has no results markers; skipping")
        return
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    stamp = f"\n_From `eval/results.json`, generated {results.get('generated_at', '—')}._\n\n"
    README.write_text(head + README_START + stamp + readme_table(results) + "\n" + README_END + tail, encoding="utf-8")
    log.info("README results table updated")


def write_outputs(results: dict) -> None:
    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    RESULTS_MD.write_text(render_markdown(results), encoding="utf-8")
    with FAILURES_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["part", "file", "expected", "got", "reason"])
        w.writeheader()
        w.writerows(results.get("failures", []))
    log.info("Wrote %s, %s, %s", RESULTS_JSON.name, RESULTS_MD.name, FAILURES_CSV.name)


# ============================================================================ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=EVAL_DIR / "config.yaml")
    parser.add_argument("--parts", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    parser.add_argument("--no-vlm", action="store_true", help="skip all vision LLM calls")
    parser.add_argument("--fresh", action="store_true", help="ignore cached per-image results")
    parser.add_argument("--limit", type=int, help="debug: cap images per part (results not for reporting)")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel OCR processes for part 2 (latency is then measured under load)")
    parser.add_argument("--threads-per-worker", type=int, default=4, help="torch threads per OCR worker")
    parser.add_argument("--update-readme", action="store_true", help="refresh the README table from results.json")
    parser.add_argument("--readme-only", action="store_true", help="only re-render README/results.md from results.json")
    args = parser.parse_args(argv)
    config.setup_logging()

    if args.readme_only:
        results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        RESULTS_MD.write_text(render_markdown(results), encoding="utf-8")
        update_readme(results)
        return 0

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    use_vlm = not args.no_vlm and bool(os.getenv("OPENAI_API_KEY"))
    if not args.no_vlm and not use_vlm:
        log.warning("OPENAI_API_KEY not set: VLM parts are skipped")

    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    if args.limit:
        log.warning("--limit is set: results are for debugging and are not written")
    results["vlm_prices"] = set_prices(cfg)
    failures = [f for f in results.get("failures", []) if str(f["part"])[0] not in {str(p) for p in args.parts}]

    if 1 in args.parts:
        results["part1"], f1 = part1(cfg, seed, args.limit)
        failures += f1
    if 2 in args.parts:
        results["part2"], f2 = part2(cfg, seed, use_vlm, args.fresh, args.limit, args.workers,
                                     args.threads_per_worker)
        failures += f2
    if 3 in args.parts:
        results["part3"], f3 = part3(cfg, use_vlm)
        failures += f3

    results["failures"] = failures
    results["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if args.limit:
        print(json.dumps({k: results.get(k) for k in ("part1", "part2", "part3")}, indent=2, default=str))
        return 0
    write_outputs(results)
    if args.update_readme:
        update_readme(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
