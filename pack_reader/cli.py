"""Command line: `python -m pack_reader inspect photo.jpg [back.jpg] --rules rules/factory.yaml ...`"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config

log = logging.getLogger("pack_reader")


def _expected(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in values or []:
        out.extend(p.strip() for p in v.split(",") if p.strip())
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pack_reader", description="Barcode + date-code verification")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="Inspect one package (one or two photos)")
    p.add_argument("images", nargs="+", type=Path, help="one photo, or two (front and back)")
    p.add_argument("--rules", type=Path, default=config.DEFAULT_RULES_PATH, help="rules YAML file")
    p.add_argument("--expected", action="append", help="expected barcode(s) for this run (repeat or comma-separate)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--vlm-all", action="store_true", help="benchmark: run the vision LLM on every image")
    mode.add_argument("--no-vlm", action="store_true", help="never call the vision LLM")
    p.add_argument("--offline", action="store_true", help="Open Food Facts from cache only")
    p.add_argument("--json", action="store_true", help="print the full JSON result")
    p.add_argument("--annotate", type=Path, help="write an annotated copy of the first image here")
    p.add_argument("-v", "--verbose", action="store_true")
    return parser


def cmd_inspect(args: argparse.Namespace) -> int:
    from . import preprocess
    from .pipeline import Inspector, result_summary
    from .preprocess import UnreadableImageError
    from .rules import RulesError

    vlm_mode = "all" if args.vlm_all else "off" if args.no_vlm else "fallback"
    inspector = Inspector(offline=args.offline or None)
    log.info("OCR model loaded in %.0f ms (not counted in stage timings)", inspector.warmup())
    try:
        result = inspector.inspect(args.images, args.rules, _expected(args.expected), vlm_mode)
    except (UnreadableImageError, RulesError, ValueError) as exc:
        log.error("%s", exc)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        s = result_summary(result)
        print(f"{s['category']}: {s['reason']}")
        print(f"  barcode  {s['barcode'] or '—'}  product {s['product'] or '—'}"
              f"{'' if s['verified'] in (None, True) else ' (unverified)'}")
        ocr_pass = f" (OCR pass {s['ocr_pass']})" if s["ocr_pass"] else ""
        cost = "—" if s["vlm_cost"] is None else f"${s['vlm_cost']:.5f}"
        print(f"  expiry   {s['expiry'] or '—'}  via {s['date_source'] or '—'}{ocr_pass}")
        print("  timings  " + "  ".join(f"{k} {v:.0f} ms" for k, v in s["timings_ms"].items()))
        print(f"  VLM cost {cost}")

    if args.annotate:
        imgs = [preprocess.load_image(p) for p in args.images]
        d = result.date
        drawn = preprocess.annotate(
            imgs, result.barcode.polygon, result.barcode.image_index, result.barcode.text,
            d.bbox if d else None, d.image_index if d else None,
            d.date.isoformat() if d and d.date else None,
        )
        preprocess.cv2.imwrite(str(args.annotate), drawn[0])
        log.info("Annotated image written to %s", args.annotate)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config.setup_logging("DEBUG" if args.verbose else None)
    if args.command == "inspect":
        return cmd_inspect(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
