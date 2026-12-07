"""Configuration: environment variables, paths and thresholds.

Everything tunable lives here so modules stay free of magic numbers. Values come from
environment variables (optionally loaded from a git-ignored `.env`).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional at runtime
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env", override=False)


def _use_system_certificates() -> None:
    """Verify TLS against the OS certificate store (works behind TLS-inspecting antivirus or
    corporate proxies). Disable with PACK_READER_SYSTEM_CERTS=0."""
    if os.getenv("PACK_READER_SYSTEM_CERTS", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


_use_system_certificates()


def _env_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        logging.getLogger(__name__).warning("Ignoring non-numeric %s=%r", name, raw)
        return None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --- Paths -------------------------------------------------------------------------------
RULES_DIR = ROOT_DIR / "rules"
DEFAULT_RULES_PATH = RULES_DIR / "factory.yaml"
CACHE_PATH = Path(os.getenv("PACK_READER_CACHE_PATH", ROOT_DIR / ".cache" / "off_cache.sqlite"))

# --- Logging -------------------------------------------------------------------------------
LOG_LEVEL = os.getenv("PACK_READER_LOG_LEVEL", "INFO").upper()

# --- Open Food Facts -----------------------------------------------------------------------
OFF_API_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}"
OFF_FIELDS = "code,product_name,brands,categories_tags,quantity"
OFF_CONTACT = os.getenv("PACK_READER_CONTACT", "").strip() or "contact not set"
OFF_USER_AGENT = f"PackReader/0.1 ({OFF_CONTACT})"
OFF_TIMEOUT_S = 5.0
OFF_MAX_READS_PER_MIN = 100  # Open Food Facts limit for product reads
OFFLINE = _env_bool("PACK_READER_OFFLINE")

# --- Barcode -------------------------------------------------------------------------------
RETAIL_FORMATS = ("EAN13", "EAN8", "UPCA", "UPCE")

# --- OCR / dates ---------------------------------------------------------------------------
OCR_LANGS = ["en"]
# EasyOCR text detection dominates CPU time (measured ~4 s at 1024 px vs ~7.5 s at 1455 px), so
# the fast pass 1 runs on a 1024 px copy and the retry pass 2 uses more pixels for small print.
OCR_MAX_SIDE = 1024           # pass 1 resizes the long side down to this
OCR_PASS2_MAX_SIDE = 1600     # pass 2 resizes the long side down to this ...
OCR_PASS2_MIN_SIDE = 1200     # ... and upscales small images to at least this
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
ADAPTIVE_BLOCK = 31           # adaptive threshold neighbourhood (odd)
ADAPTIVE_C = 10
MORPH_KERNEL = (3, 3)         # closing kernel that joins dot-matrix / inkjet dots
DATE_YEARS_BACK = 2           # passes_format_check: this year - 2 ...
DATE_YEARS_AHEAD = 6          # ... to this year + 6

# --- Vision LLM ------------------------------------------------------------------------------
VLM_PROVIDER = os.getenv("PACK_READER_VLM_PROVIDER", "openai").strip().lower()
# gpt-6-luna: OpenAI's lowest-cost model with image input + structured outputs (checked Dec 2026).
VLM_MODEL = os.getenv("PACK_READER_VLM_MODEL", "").strip() or "gpt-6-luna"
VLM_MAX_SIDE = 1024
VLM_TIMEOUT_S = 60.0
# USD per 1M tokens. Not hard-coded: unset means cost is reported as unknown (None).
VLM_PRICE_INPUT_PER_1M = _env_float("PACK_READER_VLM_PRICE_INPUT_PER_1M")
VLM_PRICE_OUTPUT_PER_1M = _env_float("PACK_READER_VLM_PRICE_OUTPUT_PER_1M")

# --- Rules -----------------------------------------------------------------------------------
DEFAULT_EXPIRING_SOON_DAYS = 30


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once (CLI, app and eval call this)."""
    logging.basicConfig(
        level=(level or LOG_LEVEL),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
