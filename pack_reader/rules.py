"""YAML rule engine: ordered rules, first match wins.

Conditions may only reference a fixed set of fact keys (no eval, no expressions):

    barcode_read, barcode_in_expected, product_found, date_read, days_to_expiry, expired

A condition is either an equality (`expired: true`, `barcode_in_expected: null`) or a comparison
mapping with one of `eq, ne, lt, lte, gt, gte` (`days_to_expiry: {lte: $expiring_soon_days}`).
Values starting with `$` are looked up in the rule file's `params`. An empty `when` always matches.
A fact that is null (unknown) only matches `eq: null`; comparisons against it are false.
"""

from __future__ import annotations

import operator
import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

FACT_KEYS = frozenset(
    {"barcode_read", "barcode_in_expected", "product_found", "date_read", "days_to_expiry", "expired"}
)
OPS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "lte": operator.le, "gt": operator.gt, "gte": operator.ge,
}


class RulesError(ValueError):
    """Invalid rules file."""


@dataclass(frozen=True)
class Condition:
    fact: str
    op: str
    value: Any

    def matches(self, facts: Mapping[str, Any]) -> bool:
        actual = facts.get(self.fact)
        if self.op in ("eq", "ne"):
            return OPS[self.op](actual, self.value)
        if actual is None or self.value is None:
            return False
        return OPS[self.op](actual, self.value)


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    reason: str
    conditions: tuple[Condition, ...]

    def matches(self, facts: Mapping[str, Any]) -> bool:
        return all(c.matches(facts) for c in self.conditions)


@dataclass
class Decision:
    category: str
    reason: str
    rule_id: str | None


@dataclass
class RuleSet:
    name: str
    description: str
    rules: list[Rule]
    params: dict[str, Any] = field(default_factory=dict)
    colors: dict[str, str] = field(default_factory=dict)
    path: Path | None = None

    @property
    def expected_barcodes(self) -> list[str]:
        return [str(b) for b in (self.params.get("expected_barcodes") or [])]

    def evaluate(self, facts: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> Decision:
        unknown = set(facts) - FACT_KEYS
        if unknown:
            raise RulesError(f"Unknown fact keys: {sorted(unknown)}")
        values = {**{k: v for k, v in self.params.items() if not isinstance(v, (list, dict))},
                  **facts, **(context or {})}
        for rule in self.rules:
            if rule.matches(facts):
                return Decision(rule.category, render(rule.reason, values), rule.id)
        return Decision("Manual check", "No rule matched", None)


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "—"


def render(template: str, values: Mapping[str, Any]) -> str:
    """Fill `{name}` placeholders; unknown or null values render as an em dash."""
    clean = _SafeDict({k: ("—" if v is None else v) for k, v in values.items()})
    return string.Formatter().vformat(template, (), clean)


def _resolve(value: Any, params: Mapping[str, Any], where: str) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        key = value[1:]
        if key not in params:
            raise RulesError(f"{where}: unknown param {value!r}")
        return params[key]
    return value


def _parse_conditions(when: Any, params: Mapping[str, Any], rule_id: str) -> tuple[Condition, ...]:
    if when is None:
        return ()
    if not isinstance(when, Mapping):
        raise RulesError(f"rule {rule_id}: 'when' must be a mapping")
    out = []
    for fact, spec in when.items():
        if fact not in FACT_KEYS:
            raise RulesError(f"rule {rule_id}: unknown fact {fact!r} (allowed: {sorted(FACT_KEYS)})")
        if isinstance(spec, Mapping):
            for op, raw in spec.items():
                if op not in OPS:
                    raise RulesError(f"rule {rule_id}: unknown operator {op!r} (allowed: {sorted(OPS)})")
                out.append(Condition(fact, op, _resolve(raw, params, f"rule {rule_id}")))
        else:
            out.append(Condition(fact, "eq", _resolve(spec, params, f"rule {rule_id}")))
    return tuple(out)


def load_rules(path: str | Path, overrides: Mapping[str, Any] | None = None) -> RuleSet:
    """Load and validate a rules file. `overrides` replace entries in `params`."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RulesError(f"Cannot read rules file {path}: {exc}") from exc
    if not isinstance(data, Mapping) or not isinstance(data.get("rules"), list) or not data["rules"]:
        raise RulesError(f"{path}: expected a mapping with a non-empty 'rules' list")

    params = dict(data.get("params") or {})
    params.update({k: v for k, v in (overrides or {}).items() if v is not None})
    rules = []
    for i, raw in enumerate(data["rules"]):
        rule_id = str(raw.get("id") or f"rule_{i + 1}")
        if "category" not in raw or "reason" not in raw:
            raise RulesError(f"rule {rule_id}: needs 'category' and 'reason'")
        rules.append(Rule(rule_id, str(raw["category"]), str(raw["reason"]),
                          _parse_conditions(raw.get("when"), params, rule_id)))
    colors = {str(k): str(v) for k, v in (data.get("categories") or {}).items()}
    return RuleSet(name=str(data.get("name") or path.stem), description=str(data.get("description") or ""),
                   rules=rules, params=params, colors=colors, path=path)


def normalize_barcode(code: str) -> str:
    """Compare codes ignoring leading zeros, so UPC-A 012345678905 == EAN-13 0012345678905."""
    code = code.strip()
    if not code.isdigit():
        return code
    return code.lstrip("0") or "0"


def build_facts(
    *,
    barcode: str | None,
    expected: list[str],
    product_found: bool,
    expiry: date | None,
    date_ok: bool,
    today: date | None = None,
) -> dict[str, Any]:
    """Facts for the rule engine. `date_read` means a date was parsed *and* passed the format check."""
    today = today or date.today()
    date_read = expiry is not None and date_ok
    days = (expiry - today).days if date_read else None
    if barcode is None or not expected:
        in_expected = None  # unknown: no code read, or no expected list for this run
    else:
        in_expected = normalize_barcode(barcode) in {normalize_barcode(e) for e in expected}
    return {
        "barcode_read": barcode is not None,
        "barcode_in_expected": in_expected,
        "product_found": product_found,
        "date_read": date_read,
        "days_to_expiry": days,
        "expired": (days < 0) if days is not None else None,
    }
