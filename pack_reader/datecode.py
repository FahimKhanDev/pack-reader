"""Expiry date reading: EasyOCR, date-code parsing and the format check.

Pass 1 OCRs a resized copy of each image. Only if no date passes `passes_format_check`, pass 2
OCRs thresholded + morphologically closed variants (normal and inverted polarity, see
`preprocess.date_pass2_variants`).

Parsing rules
-------------
- OCR confusions are fixed inside numeric runs only (O→0, I/l/|→1, S→5, B→8, Z→2).
- Expiry labels (EXP, EXPIRY, EXP DATE, BB, BBE, BEST BEFORE, USE BY, ...) and manufacture labels
  (MFG, MFD, PKD, PROD, ...) are recognised. Labels are matched to the dates that follow them in
  reading order, so both "MFG 01/25 EXP 12/26" and a header row "MFG EXP" above "01/25 12/26" work.
- An EXP-labelled date always wins; MFG-labelled dates are never returned. With two or more
  unlabelled dates the later one is taken and confidence is marked low.
- Formats: dd/mm/yyyy, dd-mm-yy, dd.mm.yyyy, yyyy-mm-dd, mm/yyyy, mm/yy, "12 DEC 2027",
  "DEC 2027", "DEC-27" (plus yyyy.mm and yyyymmdd). Day-first; a month-only date means the last
  day of that month.
"""

from __future__ import annotations

import calendar
import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from . import config, preprocess
from .models import DateResult, Point

log = logging.getLogger(__name__)

LOW_CONFIDENCE = 0.4

# ----------------------------------------------------------------------------- vocabulary
MONTHS: dict[str, int] = {}
for _i, _name in enumerate(calendar.month_name):
    if _i:
        MONTHS[_name.upper()] = _i
        MONTHS[_name[:3].upper()] = _i
MONTHS["SEPT"] = 9
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

EXP_LABEL_RE = (
    r"BEST\s*BEFORE(?:\s*END)?|BEST\s*BY|USE\s*BY|USE\s*BEFORE|"
    r"EXP(?:IRY|IRATION|IRES|IRY)?\.?\s*(?:DATE|DT)?|"
    r"B\.?\s?B\.?\s?E\.?|B\.?\s?B\.?"
)
MFG_LABEL_RE = (
    r"MFG\.?\s*(?:DATE|DT)?|MFD\.?|MANUFACTURED(?:\s*ON)?|MANUFACTURE|PKD\.?|PACKED(?:\s*ON)?|"
    r"PKG\.?\s*(?:DATE)?|PROD(?:UCED|UCTION)?\.?\s*(?:DATE)?|DOM"
)
_LABEL_RE = re.compile(rf"(?<![A-Z])(?:(?P<exp>{EXP_LABEL_RE})|(?P<mfg>{MFG_LABEL_RE}))(?![A-Z])")
_LABEL_WORDS = r"EXP|BBE|BB|MFG|MFD|PKD|PROD|USE BY|BEST BEFORE"

LABEL_MAX_GAP = 60  # chars between a label and the date it applies to

_CONFUSABLE_RUN = re.compile(r"[0-9OoIl|SBZ]+")
_CONFUSION_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})


# ----------------------------------------------------------------------------- normalisation
def normalize_ocr_text(text: str) -> str:
    """Uppercase and fix common OCR confusions inside numeric tokens.

    Letters are only rewritten inside runs that already contain a real digit, so words such as
    "BEST", "BB" or "OCT" are left alone. Month names and labels glued to digits are split off
    first ("12OCT2027" → "12 OCT 2027", "EXP12/27" → "EXP 12/27").
    """
    # Split month names / labels from adjacent digits before touching confusables.
    text = re.sub(rf"(?i)(?<=\d)({_MONTH_RE})", r" \1", text)
    text = re.sub(rf"(?i)({_MONTH_RE})(?=\d)", r"\1 ", text)
    text = re.sub(rf"(?i)(?<![A-Za-z])({_LABEL_WORDS})(?=[0-9])", r"\1 ", text)
    # Month names with a digit inside: 0CT → OCT, N0V → NOV, 5EP → SEP.
    text = re.sub(r"(?i)(?<![A-Za-z0-9])0CT(?![A-Za-z])", "OCT", text)
    text = re.sub(r"(?i)(?<![A-Za-z0-9])N0V(?![A-Za-z])", "NOV", text)
    text = re.sub(r"(?i)(?<![A-Za-z0-9])5EP(T?)(?![A-Za-z])", r"SEP\1", text)

    def fix(match: re.Match[str]) -> str:
        run = match.group(0)
        return run.translate(_CONFUSION_MAP) if any(c.isdigit() for c in run) else run

    text = _CONFUSABLE_RUN.sub(fix, text).upper()
    return re.sub(r"[ \t]+", " ", text).strip()


# ----------------------------------------------------------------------------- date candidates
@dataclass
class Candidate:
    date: date
    start: int
    end: int
    raw: str
    month_only: bool = False
    swapped: bool = False          # parsed month-first because day-first was impossible
    label: str | None = None
    kind: str = "none"             # exp | mfg | none


def _year(raw: str) -> int:
    y = int(raw)
    return 2000 + y if len(raw) == 2 else y


def _end_of_month(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _make_date(year: int, month: int, day: int | None) -> tuple[date, bool] | None:
    """Build a date, day-first. Falls back to swapping day/month if day-first is impossible."""
    try:
        if day is None:
            return _end_of_month(year, month), False
        return date(year, month, day), False
    except ValueError:
        pass
    if day is not None:
        try:
            return date(year, day, month), True
        except ValueError:
            return None
    return None


_SEP = r"\s*[-/.]\s*"
_Y = r"(?P<y>\d{4}|\d{2})"
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("iso", re.compile(rf"(?<!\d)(?P<y>(?:19|20)\d{{2}}){_SEP}(?P<m>\d{{1,2}}){_SEP}(?P<d>\d{{1,2}})(?!\d)")),
    ("dmy", re.compile(rf"(?<!\d)(?P<d>\d{{1,2}}){_SEP}(?P<m>\d{{1,2}}){_SEP}{_Y}(?!\d)")),
    ("dmy_space", re.compile(r"(?<!\d)(?P<d>\d{1,2}) (?P<m>\d{1,2}) (?P<y>20\d{2})(?!\d)")),
    ("d_mon_y", re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})\s*[-/.]?\s*(?P<mon>{_MONTH_RE})\s*[-/.,]?\s*{_Y}(?!\d)")),
    ("mon_y", re.compile(rf"(?<![A-Z])(?P<mon>{_MONTH_RE})\s*[-/.,]?\s*{_Y}(?!\d)")),
    ("iso_compact", re.compile(r"(?<!\d)(?P<y>20\d{2})(?P<m>[01]\d)(?P<d>[0-3]\d)(?!\d)")),
    ("ym", re.compile(rf"(?<!\d)(?P<y>20\d{{2}}){_SEP}(?P<m>\d{{1,2}})(?![\d])")),
    ("my", re.compile(rf"(?<![\d/.-])(?P<m>\d{{1,2}}){_SEP}{_Y}(?![\d/.-]?\d)")),
]


def _parse_match(kind: str, m: re.Match[str]) -> tuple[date, bool, bool] | None:
    g = m.groupdict()
    if "mon" in g and g["mon"]:
        month = MONTHS[g["mon"]]
    else:
        month = int(g["m"])
    year = _year(g["y"])
    day = int(g["d"]) if g.get("d") else None
    if not 1 <= year <= 9999:
        return None
    if kind in ("iso", "iso_compact"):
        try:
            return date(year, month, day), False, False
        except ValueError:
            return None
    if day is None and not 1 <= month <= 12:
        return None
    built = _make_date(year, month, day)
    if built is None:
        return None
    return built[0], day is None, built[1]


def find_date_candidates(text: str) -> list[Candidate]:
    """All non-overlapping dates in normalised text, in reading order."""
    taken: list[tuple[int, int]] = []
    found: list[Candidate] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            parsed = _parse_match(kind, m)
            if parsed is None:
                continue
            d, month_only, swapped = parsed
            taken.append((s, e))
            found.append(Candidate(d, s, e, m.group(0), month_only=month_only, swapped=swapped))
    return sorted(found, key=lambda c: c.start)


def assign_labels(text: str, candidates: list[Candidate]) -> None:
    """Attach labels to dates in reading order (FIFO queue of pending labels)."""
    labels = [
        (m.start(), m.end(), "exp" if m.group("exp") else "mfg", re.sub(r"\s+", " ", m.group(0)).strip(" .:"))
        for m in _LABEL_RE.finditer(text)
    ]
    events = sorted([(s, 0, i) for i, (s, *_r) in enumerate(labels)] + [(c.start, 1, i) for i, c in enumerate(candidates)])
    pending: list[tuple[int, str, str]] = []  # (label_end, kind, label)
    for pos, typ, idx in events:
        if typ == 0:
            s, e, kind, label = labels[idx]
            if any(c.start <= s < c.end for c in candidates):
                continue  # label text inside a date match (e.g. a month name)
            pending.append((e, kind, label))
            continue
        cand = candidates[idx]
        pending = [p for p in pending if cand.start - p[0] <= LABEL_MAX_GAP]
        if pending:
            _end, kind, label = pending.pop(0)
            cand.kind, cand.label = kind, label


# ----------------------------------------------------------------------------- format check
def passes_format_check(d: date | None, today: date | None = None) -> bool:
    """Parsed successfully and the year is within (this year − 2) .. (this year + 6)."""
    if d is None:
        return False
    year = (today or date.today()).year
    return year - config.DATE_YEARS_BACK <= d.year <= year + config.DATE_YEARS_AHEAD


# ----------------------------------------------------------------------------- selection
@dataclass
class OcrBox:
    points: list[Point]
    text: str
    conf: float


@dataclass
class _Doc:
    text: str = ""
    spans: list[tuple[int, int, OcrBox]] = field(default_factory=list)
    line_spans: list[tuple[int, int]] = field(default_factory=list)


def _group_lines(boxes: Sequence[OcrBox]) -> list[list[OcrBox]]:
    """Group OCR boxes into text lines by vertical overlap, each sorted left to right."""
    def yc(b: OcrBox) -> float:
        return sum(p[1] for p in b.points) / 4

    def height(b: OcrBox) -> float:
        ys = [p[1] for p in b.points]
        return max(ys) - min(ys)

    lines: list[list[OcrBox]] = []
    for box in sorted(boxes, key=yc):
        for line in lines:
            ref = line[-1]
            if abs(yc(box) - yc(ref)) <= 0.5 * max(height(ref), height(box), 1):
                line.append(box)
                break
        else:
            lines.append([box])
    return [sorted(line, key=lambda b: min(p[0] for p in b.points)) for line in lines]


def _build_doc(boxes: Sequence[OcrBox]) -> _Doc:
    doc = _Doc()
    parts: list[str] = []
    pos = 0
    for li, line in enumerate(_group_lines(boxes)):
        if li:
            parts.append("\n")
            pos += 1
        line_start = pos
        for bi, box in enumerate(line):
            if bi:
                parts.append(" ")
                pos += 1
            norm = normalize_ocr_text(box.text)
            parts.append(norm)
            doc.spans.append((pos, pos + len(norm), box))
            pos += len(norm)
        doc.line_spans.append((line_start, pos))
    doc.text = "".join(parts)
    return doc


def _bbox_and_conf(doc: _Doc, start: int, end: int) -> tuple[list[Point] | None, float]:
    hit = [box for s, e, box in doc.spans if s < end and start < e]
    if not hit:
        return None, 0.0
    xs = [p[0] for b in hit for p in b.points]
    ys = [p[1] for b in hit for p in b.points]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], sum(b.conf for b in hit) / len(hit)


def _line_text(doc: _Doc, start: int) -> str:
    for s, e in doc.line_spans:
        if s <= start <= e:
            return doc.text[s:e]
    return doc.text


def select_expiry(candidates: list[Candidate], today: date | None = None) -> tuple[Candidate | None, float]:
    """Pick the expiry date and a confidence multiplier (applied to OCR confidence)."""
    exp = [c for c in candidates if c.kind == "exp"]
    unlabelled = [c for c in candidates if c.kind == "none"]
    pool, factor = (exp, 1.0) if exp else (unlabelled, 0.8)
    if not pool:
        return None, 0.0
    if not exp and len(unlabelled) >= 2:
        factor = LOW_CONFIDENCE  # two+ unlabelled dates: take the later one, low confidence
    passing = [c for c in pool if passes_format_check(c.date, today)]
    chosen = max(passing or pool, key=lambda c: c.date)
    if chosen.swapped:
        factor *= 0.6
    return chosen, factor


def extract_from_boxes(boxes: Sequence[OcrBox], today: date | None = None) -> DateResult:
    doc = _build_doc(boxes)
    candidates = find_date_candidates(doc.text)
    assign_labels(doc.text, candidates)
    chosen, factor = select_expiry(candidates, today)
    if chosen is None:
        return DateResult(date=None, raw_text=doc.text[:300], confidence=0.0, passed_check=False)
    bbox, ocr_conf = _bbox_and_conf(doc, chosen.start, chosen.end)
    return DateResult(
        date=chosen.date,
        raw_text=_line_text(doc, chosen.start),
        label=chosen.label if chosen.kind == "exp" else None,
        confidence=round(min(1.0, ocr_conf * factor), 3),
        source="ocr",
        passed_check=passes_format_check(chosen.date, today),
        bbox=bbox,
    )


def extract_date_from_text(text: str, today: date | None = None) -> DateResult:
    """Text-only entry point (tests, ground-truth checks): one OCR box per line, confidence 1."""
    boxes = [
        OcrBox(points=[(0, i * 20), (100, i * 20), (100, i * 20 + 10), (0, i * 20 + 10)], text=line, conf=1.0)
        for i, line in enumerate(text.splitlines())
        if line.strip()
    ]
    return extract_from_boxes(boxes, today)


def parse_date_string(text: str) -> date | None:
    """Parse a single date transcription (no labels needed) to a date, or None."""
    candidates = find_date_candidates(normalize_ocr_text(text))
    return candidates[0].date if candidates else None


# ----------------------------------------------------------------------------- OCR
_READER = None
_READER_LOCK = threading.Lock()


def get_reader():
    """Load the EasyOCR reader once per process (CPU)."""
    global _READER
    with _READER_LOCK:
        if _READER is None:
            import warnings

            import easyocr  # heavy import, deferred

            # Torch warns about deprecated quantisation and pin_memory without a GPU: harmless on CPU.
            warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")
            warnings.filterwarnings("ignore", message=".*pin_memory.*")
            log.info("Loading EasyOCR reader (%s, CPU)", config.OCR_LANGS)
            _READER = easyocr.Reader(config.OCR_LANGS, gpu=False, verbose=False)
    return _READER


def ocr_boxes(img: np.ndarray, scale: float = 1.0) -> list[OcrBox]:
    """Run EasyOCR; box coordinates are mapped back to the original image via `scale`."""
    results = get_reader().readtext(img, detail=1, paragraph=False)
    boxes = []
    for pts, text, conf in results:
        points = [(round(float(x) / scale), round(float(y) / scale)) for x, y in pts]
        boxes.append(OcrBox(points=points, text=str(text), conf=float(conf)))
    log.debug("OCR: %s", " | ".join(b.text for b in boxes))
    return boxes


def _pass_variants(pass_no: int, img: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
    if pass_no == 1:
        resized, scale = preprocess.resize_long_side(img, config.OCR_MAX_SIDE)
        return [("resized", resized, scale)]
    return preprocess.date_pass2_variants(img)


def read_date(images: Sequence[np.ndarray], today: date | None = None) -> DateResult:
    """OCR pass 1 on every image, then pass 2 only if no date passed the format check."""
    best: DateResult | None = None
    for pass_no in (1, 2):
        for idx, img in enumerate(images):
            for name, variant, scale in _pass_variants(pass_no, img):
                result = extract_from_boxes(ocr_boxes(variant, scale), today)
                result.ocr_pass, result.image_index = pass_no, idx
                log.info("OCR pass %d (%s, image %d): date=%s check=%s",
                         pass_no, name, idx, result.date, result.passed_check)
                if result.passed_check:
                    return result
                if best is None or (best.date is None and result.date is not None):
                    best = result
    return best or DateResult(date=None)
