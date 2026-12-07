from __future__ import annotations

import requests

from pack_reader import config
from pack_reader.lookup import ProductLookup


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.headers: dict[str, str] = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


FOUND = {
    "status": 1,
    "product": {"code": "123", "product_name": "Oat drink", "brands": "Acme",
                "categories_tags": ["en:beverages"], "quantity": "1 L"},
}


def make(tmp_path, responses, offline=False):
    session = FakeSession(responses)
    return ProductLookup(cache_path=tmp_path / "c.sqlite", offline=offline, session=session), session


def test_found_and_cached(tmp_path):
    lk, session = make(tmp_path, [FakeResponse(200, FOUND)])
    p = lk.lookup("123")
    assert p.found and p.verified and p.name == "Oat drink" and p.brand == "Acme"
    assert not p.from_cache
    p2 = lk.lookup("123")
    assert p2.found and p2.from_cache
    assert len(session.calls) == 1  # cache hit made no network call


def test_user_agent_and_fields(tmp_path):
    lk, session = make(tmp_path, [FakeResponse(200, FOUND)])
    lk.lookup("123")
    assert session.headers["User-Agent"].startswith("PackReader/0.1 (")
    url, params = session.calls[0]
    assert url.endswith("/api/v2/product/123")
    assert params["fields"] == config.OFF_FIELDS


def test_not_found_is_cached(tmp_path):
    lk, session = make(tmp_path, [FakeResponse(404, {"status": 0})])
    assert lk.lookup("999").status == "not_found"
    again = lk.lookup("999")
    assert again.status == "not_found" and again.from_cache
    assert len(session.calls) == 1


def test_status_zero_is_not_found(tmp_path):
    lk, _ = make(tmp_path, [FakeResponse(200, {"status": 0, "status_verbose": "product not found"})])
    assert lk.lookup("888").status == "not_found"


def test_network_error_is_unavailable_and_not_cached(tmp_path):
    lk, session = make(tmp_path, [requests.ConnectionError("down"), FakeResponse(200, FOUND)])
    assert lk.lookup("123").status == "lookup_unavailable"
    assert lk.lookup("123").found  # retried, because failures are not cached
    assert len(session.calls) == 2


def test_offline_uses_cache_only(tmp_path):
    lk, session = make(tmp_path, [FakeResponse(200, FOUND)])
    lk.lookup("123")
    offline = ProductLookup(cache_path=tmp_path / "c.sqlite", offline=True, session=FakeSession([]))
    assert offline.lookup("123").found
    assert offline.lookup("456").status == "lookup_unavailable"
