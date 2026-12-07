"""Product lookup via the Open Food Facts API, with a local SQLite cache.

- Cache keyed by barcode, storing found *and* not-found results with a timestamp.
- A cache hit makes no network call. Offline mode answers from the cache only.
- Network problems return status ``lookup_unavailable`` instead of raising.
- A small in-process limiter keeps us under Open Food Facts' 100 product reads per minute.

Open Food Facts data is licensed under the ODbL.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

import requests

from . import config
from .models import Product

log = logging.getLogger(__name__)

FOUND_TTL_S = 30 * 24 * 3600      # re-check found products after 30 days
NOT_FOUND_TTL_S = 7 * 24 * 3600   # products get added to OFF, so retry misses after a week


class RateLimiter:
    """Sliding-window limiter: at most `max_calls` per `period_s` seconds."""

    def __init__(self, max_calls: int, period_s: float = 60.0) -> None:
        self.max_calls = max_calls
        self.period_s = period_s
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= self.period_s:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                sleep_s = self.period_s - (now - self._calls[0])
                log.info("Open Food Facts rate limit reached, sleeping %.1fs", sleep_s)
                time.sleep(max(sleep_s, 0))
                self._calls.popleft()
            self._calls.append(time.monotonic())


class ProductCache:
    """SQLite cache of Open Food Facts answers (including negative results)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS products ("
            " barcode TEXT PRIMARY KEY, status TEXT NOT NULL,"
            " payload TEXT, fetched_at REAL NOT NULL)"
        )
        self._conn.commit()

    def get(self, barcode: str) -> tuple[str, dict | None, float] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT status, payload, fetched_at FROM products WHERE barcode = ?", (barcode,)
            ).fetchone()
        if row is None:
            return None
        status, payload, fetched_at = row
        return status, (json.loads(payload) if payload else None), fetched_at

    def put(self, barcode: str, status: str, payload: dict | None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO products (barcode, status, payload, fetched_at)"
                " VALUES (?, ?, ?, ?)",
                (barcode, status, json.dumps(payload) if payload else None, time.time()),
            )
            self._conn.commit()


def _product_from_payload(barcode: str, payload: dict, from_cache: bool) -> Product:
    return Product(
        barcode=barcode,
        status="found",
        name=(payload.get("product_name") or None),
        brand=(payload.get("brands") or None),
        categories=list(payload.get("categories_tags") or []),
        quantity=(payload.get("quantity") or None),
        verified=True,
        from_cache=from_cache,
    )


class ProductLookup:
    """Open Food Facts client with cache, timeout, rate limit and offline mode."""

    def __init__(
        self,
        cache_path: Path | str = config.CACHE_PATH,
        offline: bool = config.OFFLINE,
        session: requests.Session | None = None,
        timeout_s: float = config.OFF_TIMEOUT_S,
    ) -> None:
        self.cache = ProductCache(cache_path)
        self.offline = offline
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = config.OFF_USER_AGENT
        self.timeout_s = timeout_s
        self.limiter = RateLimiter(config.OFF_MAX_READS_PER_MIN, 60.0)

    def lookup(self, barcode: str) -> Product:
        cached = self.cache.get(barcode)
        if cached is not None:
            status, payload, fetched_at = cached
            age = time.time() - fetched_at
            ttl = FOUND_TTL_S if status == "found" else NOT_FOUND_TTL_S
            if self.offline or age < ttl:
                log.debug("Cache hit for %s (%s, %.0fs old)", barcode, status, age)
                if status == "found" and payload is not None:
                    return _product_from_payload(barcode, payload, from_cache=True)
                return Product(barcode=barcode, status="not_found", from_cache=True)

        if self.offline:
            log.info("Offline mode and %s not cached", barcode)
            return Product(barcode=barcode, status="lookup_unavailable")

        return self._fetch(barcode)

    def _fetch(self, barcode: str) -> Product:
        url = config.OFF_API_URL.format(barcode=barcode)
        self.limiter.wait()
        try:
            resp = self.session.get(url, params={"fields": config.OFF_FIELDS}, timeout=self.timeout_s)
        except requests.RequestException as exc:
            log.warning("Open Food Facts unavailable for %s: %s", barcode, exc)
            return Product(barcode=barcode, status="lookup_unavailable")

        if resp.status_code == 404:
            self.cache.put(barcode, "not_found", None)
            return Product(barcode=barcode, status="not_found")
        if resp.status_code != 200:
            log.warning("Open Food Facts HTTP %s for %s", resp.status_code, barcode)
            return Product(barcode=barcode, status="lookup_unavailable")

        try:
            data = resp.json()
        except ValueError:
            log.warning("Open Food Facts returned non-JSON for %s", barcode)
            return Product(barcode=barcode, status="lookup_unavailable")

        if data.get("status") == 1 and isinstance(data.get("product"), dict):
            payload = data["product"]
            self.cache.put(barcode, "found", payload)
            return _product_from_payload(barcode, payload, from_cache=False)

        self.cache.put(barcode, "not_found", None)
        return Product(barcode=barcode, status="not_found")
