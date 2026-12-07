from __future__ import annotations

from datetime import date

import pytest

from pack_reader.datecode import (
    LOW_CONFIDENCE,
    extract_date_from_text,
    find_date_candidates,
    normalize_ocr_text,
    parse_date_string,
    passes_format_check,
)

TODAY = date(2026, 12, 7)


def read(text: str):
    return extract_date_from_text(text, today=TODAY)


# --------------------------------------------------------------------------- formats
@pytest.mark.parametrize(
    "text, expected",
    [
        ("EXP 12/05/2027", date(2027, 5, 12)),      # dd/mm/yyyy (day-first)
        ("EXP 12-05-27", date(2027, 5, 12)),        # dd-mm-yy
        ("EXP 12.05.2027", date(2027, 5, 12)),      # dd.mm.yyyy
        ("EXP 2027-05-12", date(2027, 5, 12)),      # yyyy-mm-dd
        ("EXP 2027.05.12", date(2027, 5, 12)),      # yyyy.mm.dd
        ("EXP 05/2027", date(2027, 5, 31)),         # mm/yyyy -> last day
        ("EXP 02/28", date(2028, 2, 29)),           # mm/yy -> last day (leap year)
        ("EXP 11/27", date(2027, 11, 30)),
        ("EXP 12 DEC 2027", date(2027, 12, 12)),    # dd MON yyyy
        ("EXP 12DEC2027", date(2027, 12, 12)),      # glued
        ("EXP 03-JAN-28", date(2028, 1, 3)),
        ("EXP DEC 2027", date(2027, 12, 31)),       # MON yyyy -> last day
        ("EXP DEC-27", date(2027, 12, 31)),         # MON-yy
        ("EXP SEPT 2027", date(2027, 9, 30)),
        ("EXP 1 June 2027", date(2027, 6, 1)),      # full month name, any case
        ("EXP 20270512", date(2027, 5, 12)),        # compact yyyymmdd
        ("EXP 12 05 2027", date(2027, 5, 12)),      # space separated, 4-digit year
    ],
)
def test_formats(text, expected):
    result = read(text)
    assert result.date == expected
    assert result.passed_check


def test_day_first_is_default():
    assert read("EXP 03/04/2027").date == date(2027, 4, 3)


def test_impossible_day_first_falls_back_to_month_first_with_lower_confidence():
    result = read("EXP 05/25/2027")
    assert result.date == date(2027, 5, 25)
    assert result.confidence < 1.0


def test_invalid_date_is_rejected():
    assert read("EXP 31/02/2027").date is None
    assert read("EXP 13/2027").date is None


# --------------------------------------------------------------------------- labels
@pytest.mark.parametrize(
    "label",
    ["EXP", "EXP.", "EXP:", "EXPIRY", "EXPIRY DATE", "EXP DATE", "BB", "BBE", "BEST BEFORE",
     "Best Before End", "USE BY", "Use by:", "EXPIRES"],
)
def test_expiry_labels(label):
    result = read(f"{label} 12/2027")
    assert result.date == date(2027, 12, 31)
    assert result.label is not None


def test_label_glued_to_digits():
    assert read("EXP12/2027").date == date(2027, 12, 31)
    assert read("BB12/2027").date == date(2027, 12, 31)


@pytest.mark.parametrize(
    "text",
    [
        "MFG 01/2026 EXP 12/2027",
        "EXP 12/2027 MFG 01/2026",
        "MFD: 05/01/2026  BEST BEFORE: 31/12/2027",
        "PKD 01.06.2026\nUSE BY 31.12.2027",
        "PROD 2026-01-05 EXP 2027-12-31",
        "MFG EXP\n01/2026 12/2027",                  # header row above value row
    ],
)
def test_always_pick_exp_never_mfg(text):
    result = read(text)
    assert result.date is not None
    assert result.date.year == 2027 and result.date.month == 12


def test_mfg_later_than_exp_still_picks_exp():
    # Odd but possible (misprint): the labelled EXP must win even if MFG is later.
    result = read("EXP 01/2027 MFG 06/2027")
    assert result.date == date(2027, 1, 31)


def test_only_mfg_date_returns_none():
    result = read("MFG 01/2026")
    assert result.date is None
    assert not result.passed_check


def test_single_unlabelled_date():
    result = read("L2345 12/2027")
    assert result.date == date(2027, 12, 31)
    assert result.label is None
    assert LOW_CONFIDENCE < result.confidence < 1.0


def test_two_unlabelled_dates_take_later_with_low_confidence():
    result = read("01/03/2026 01/09/2027")
    assert result.date == date(2027, 9, 1)
    assert result.confidence <= LOW_CONFIDENCE


# --------------------------------------------------------------------------- OCR confusions
@pytest.mark.parametrize(
    "text, expected",
    [
        ("EXP 12/O5/2O27", date(2027, 5, 12)),   # O -> 0
        ("EXP l2/05/2027", date(2027, 5, 12)),   # l -> 1
        ("EXP I2/05/2027", date(2027, 5, 12)),   # I -> 1
        ("EXP 12/05/2O2S", date(2025, 5, 12)),   # S -> 5
        ("EXP 1B/05/2027", date(2027, 5, 18)),   # B -> 8
        ("EXP 12/05/Z027", date(2027, 5, 12)),   # Z -> 2
        ("EXP 12 0CT 2027", date(2027, 10, 12)),  # zero in a month name
        ("EXP 12OCT2027", date(2027, 10, 12)),   # month glued to digits
    ],
)
def test_ocr_confusions(text, expected):
    assert extract_date_from_text(text, today=date(2025, 1, 1)).date == expected


def test_confusions_only_inside_numeric_tokens():
    norm = normalize_ocr_text("BEST BEFORE OCT 2O27 BOX")
    assert "BEST BEFORE OCT 2027 BOX" == norm


# --------------------------------------------------------------------------- format check
def test_format_check_window():
    assert passes_format_check(date(2024, 1, 1), TODAY)       # this year - 2
    assert passes_format_check(date(2032, 12, 31), TODAY)     # this year + 6
    assert not passes_format_check(date(2023, 12, 31), TODAY)
    assert not passes_format_check(date(2033, 1, 1), TODAY)
    assert not passes_format_check(None, TODAY)


def test_out_of_range_year_fails_check():
    result = read("EXP 12/05/2045")
    assert result.date == date(2045, 5, 12)
    assert not result.passed_check


def test_prefers_candidate_that_passes_check():
    # A price-like token parses as a far-future month/year; the real date should win.
    result = read("1.99 12/05/2027")
    assert result.date == date(2027, 5, 12)
    assert result.passed_check


def test_no_date():
    result = read("INGREDIENTS: WATER, SUGAR")
    assert result.date is None and not result.passed_check


def test_times_and_lot_codes_are_not_dates():
    assert find_date_candidates(normalize_ocr_text("L23045 12:34")) == []


def test_parse_date_string():
    assert parse_date_string("2019.03.12") == date(2019, 3, 12)
    assert parse_date_string("MAR 2020") == date(2020, 3, 31)
    assert parse_date_string("no date here") is None
