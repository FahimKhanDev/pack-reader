from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


def test_gt_date_from_components():
    assert run_eval.gt_date({"year": "2021", "month": "08", "day": "03"}) == date(2021, 8, 3)
    assert run_eval.gt_date({"year": "21", "month": "11", "day": "11"}) == date(2021, 11, 11)
    assert run_eval.gt_date({"year": "2023", "month": "JUN"}) == date(2023, 6, 30)  # month-only → last day
    assert run_eval.gt_date({"year": "2024", "month": "02"}) == date(2024, 2, 29)
    assert run_eval.gt_date({"month": "05", "day": "01"}) is None                  # no year: unscorable
    assert run_eval.gt_date({"year": "2021", "month": "13", "day": "01"}) is None


def test_latency_stats():
    stats = run_eval.latency([10.0, 20.0, 30.0, None])
    assert stats["n"] == 3 and stats["median_ms"] == 20.0
    assert run_eval.latency([])["median_ms"] is None


def test_unmeasured_values_render_as_dash():
    table = run_eval.readme_table({})
    assert "—" in table and "%" not in table
    md = run_eval.render_markdown({})
    assert "Not run" in md
