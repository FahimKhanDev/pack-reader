from __future__ import annotations

from datetime import date, timedelta

import pytest

from pack_reader.config import RULES_DIR
from pack_reader.rules import FACT_KEYS, RulesError, build_facts, load_rules, normalize_barcode

TODAY = date(2026, 12, 7)
GOOD = "4006381333931"


def facts(barcode=GOOD, expected=(GOOD,), expiry=TODAY + timedelta(days=100), date_ok=True, found=True):
    return build_facts(barcode=barcode, expected=list(expected), product_found=found,
                       expiry=expiry, date_ok=date_ok, today=TODAY)


def ctx(f, barcode=GOOD, expected=(GOOD,), expiry=TODAY + timedelta(days=100)):
    return {"barcode": barcode, "expected": ", ".join(expected),
            "expiry_date": expiry.isoformat() if expiry else None}


@pytest.fixture(scope="module")
def factory():
    return load_rules(RULES_DIR / "factory.yaml")


@pytest.fixture(scope="module")
def expiry():
    return load_rules(RULES_DIR / "expiry.yaml")


# --------------------------------------------------------------------------- factory.yaml
def test_factory_rule_order(factory):
    assert [r.id for r in factory.rules] == [
        "barcode_unreadable", "no_expected_barcode", "wrong_product", "date_unreadable", "expired", "pass"
    ]


def test_factory_barcode_unreadable(factory):
    f = facts(barcode=None)
    d = factory.evaluate(f, ctx(f, barcode=None))
    assert (d.category, d.reason, d.rule_id) == ("Manual check", "Barcode unreadable", "barcode_unreadable")


def test_factory_unreadable_barcode_beats_unreadable_date(factory):
    f = facts(barcode=None, expiry=None, date_ok=False)
    assert factory.evaluate(f).rule_id == "barcode_unreadable"


def test_factory_wrong_product(factory):
    f = facts(barcode="5901234123457")
    d = factory.evaluate(f, ctx(f, barcode="5901234123457"))
    assert d.category == "Reject"
    assert d.reason == f"Wrong product: 5901234123457 is not {GOOD}"


def test_factory_wrong_product_beats_expired(factory):
    exp = TODAY - timedelta(days=1)
    f = facts(barcode="5901234123457", expiry=exp)
    assert factory.evaluate(f).rule_id == "wrong_product"


def test_factory_no_expected_list(factory):
    f = facts(expected=())
    d = factory.evaluate(f, ctx(f, expected=()))
    assert d.category == "Manual check" and d.rule_id == "no_expected_barcode"


def test_factory_date_unreadable(factory):
    f = facts(expiry=None, date_ok=False)
    d = factory.evaluate(f, ctx(f, expiry=None))
    assert (d.category, d.reason) == ("Manual check", "Date code unreadable")


def test_factory_date_failing_format_check_counts_as_unreadable(factory):
    f = facts(expiry=date(2045, 1, 1), date_ok=False)
    assert factory.evaluate(f).rule_id == "date_unreadable"


def test_factory_expired(factory):
    exp = TODAY - timedelta(days=3)
    f = facts(expiry=exp)
    d = factory.evaluate(f, ctx(f, expiry=exp))
    assert (d.category, d.reason) == ("Reject", f"Expired on {exp.isoformat()}")


def test_factory_expires_today_is_not_expired(factory):
    f = facts(expiry=TODAY)
    assert factory.evaluate(f).category == "Pass"


def test_factory_pass(factory):
    f = facts()
    d = factory.evaluate(f, ctx(f))
    assert d.category == "Pass" and GOOD in d.reason


def test_factory_upc_matches_ean_with_leading_zero(factory):
    f = facts(barcode="012345678905", expected=("0012345678905",))
    assert f["barcode_in_expected"] is True
    assert factory.evaluate(f).category == "Pass"


# --------------------------------------------------------------------------- expiry.yaml
def test_expiry_rule_order(expiry):
    assert [r.id for r in expiry.rules] == ["date_unreadable", "expired", "expiring_soon", "fresh"]
    assert expiry.params["expiring_soon_days"] == 30


def test_expiry_date_unreadable_is_manual_check(expiry):
    f = facts(expiry=None, date_ok=False)
    assert expiry.evaluate(f).category == "Manual check"


def test_expiry_does_not_need_barcode(expiry):
    f = facts(barcode=None, expiry=TODAY + timedelta(days=90))
    assert expiry.evaluate(f).category == "Fresh"


@pytest.mark.parametrize(
    "days, category",
    [(-30, "Expired"), (-1, "Expired"), (0, "Expiring soon"), (1, "Expiring soon"),
     (30, "Expiring soon"), (31, "Fresh"), (400, "Fresh")],
)
def test_expiry_boundaries(expiry, days, category):
    exp = TODAY + timedelta(days=days)
    f = facts(expiry=exp)
    assert expiry.evaluate(f, ctx(f, expiry=exp)).category == category


def test_expiry_threshold_override():
    rs = load_rules(RULES_DIR / "expiry.yaml", overrides={"expiring_soon_days": 7})
    f = facts(expiry=TODAY + timedelta(days=10))
    assert rs.evaluate(f).category == "Fresh"


def test_expiry_reason_mentions_days(expiry):
    exp = TODAY + timedelta(days=12)
    f = facts(expiry=exp)
    d = expiry.evaluate(f, ctx(f, expiry=exp))
    assert "in 12 days" in d.reason and "threshold 30" in d.reason


# --------------------------------------------------------------------------- engine safety
def test_only_fixed_fact_keys_allowed(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rules:\n  - {id: x, when: {__import__: 1}, category: A, reason: r}\n")
    with pytest.raises(RulesError, match="unknown fact"):
        load_rules(p)


def test_unknown_operator_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rules:\n  - {id: x, when: {days_to_expiry: {eval: '1+1'}}, category: A, reason: r}\n")
    with pytest.raises(RulesError, match="unknown operator"):
        load_rules(p)


def test_unknown_param_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rules:\n  - {id: x, when: {days_to_expiry: {lt: $nope}}, category: A, reason: r}\n")
    with pytest.raises(RulesError, match="unknown param"):
        load_rules(p)


def test_empty_rules_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rules: []\n")
    with pytest.raises(RulesError):
        load_rules(p)


def test_no_match_falls_back_to_manual_check(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("rules:\n  - {id: x, when: {expired: true}, category: A, reason: r}\n")
    d = load_rules(p).evaluate(facts())
    assert d.category == "Manual check" and d.rule_id is None


def test_facts_use_only_allowed_keys():
    assert set(facts()) == FACT_KEYS


def test_normalize_barcode():
    assert normalize_barcode("0012345678905") == normalize_barcode("012345678905")
    assert normalize_barcode("ABC") == "ABC"
