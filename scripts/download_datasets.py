"""Download the public evaluation datasets into eval/datasets/ (git-ignored, never committed).

Datasets
--------
barcode : DEAL KAIST Lab barcode dataset (Do & Kim, arXiv:2102.07354). The KAIST page now points to
          Zenodo record 13586402 (CC BY 4.0 there; listed as CC BY 3.0 on BenSouchet/barcode-datasets).
expdate : ExpDate "Products-Real" (Seker & Ahn, Expert Systems with Applications, 2022), from the
          Hugging Face repo dimun/ExpirationDate. Only the zip is downloaded: the repo's dataset
          loading script is never run.

Usage
-----
    python -I scripts/download_datasets.py                 # everything
    python -I scripts/download_datasets.py --only expdate
    python -I scripts/download_datasets.py --list barcode  # list archive members without downloading
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

try:  # use the OS certificate store (needed behind TLS-inspecting antivirus/proxies)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

log = logging.getLogger("download_datasets")

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "eval" / "datasets"
USER_AGENT = "PackReader/0.1 dataset downloader"
CHUNK = 1 << 20


@dataclass(frozen=True)
class Archive:
    dataset: str
    url: str
    filename: str
    md5: str | None = None


ZENODO = "https://zenodo.org/records/13586402/files/{name}?download=1"
HF = "https://huggingface.co/datasets/dimun/ExpirationDate/resolve/main/{name}?download=true"

ARCHIVES: dict[str, list[Archive]] = {
    # barcode_bb.zip holds the EAN-13 images (code = first 13 characters of each filename).
    "barcode": [
        Archive("barcode", ZENODO.format(name="barcode_bb.zip"), "barcode_bb.zip",
                md5="673818b701aa817df95265f01cc7c7e0"),
    ],
    "expdate": [
        Archive("expdate", HF.format(name="Products-Real.zip"), "Products-Real.zip"),
    ],
}


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests.

    Lets `zipfile` read an archive's central directory (at the end of the file) without
    downloading the whole archive.
    """

    def __init__(self, url: str, session: requests.Session) -> None:
        self.url, self.session, self.pos = url, session, 0
        head = session.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        self.url = head.url
        self.size = int(head.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        resp = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
        resp.raise_for_status()
        data = resp.content
        self.pos += len(data)
        return data


def list_remote(archive: Archive, session: requests.Session, limit: int = 40) -> None:
    with zipfile.ZipFile(HttpRangeFile(archive.url, session)) as zf:
        infos = zf.infolist()
        log.info("%s: %d members", archive.filename, len(infos))
        suffixes: dict[str, int] = {}
        for info in infos:
            suffixes[Path(info.filename).suffix.lower()] = suffixes.get(Path(info.filename).suffix.lower(), 0) + 1
        log.info("by extension: %s", suffixes)
        for info in infos[:limit]:
            log.info("  %10d  %s", info.file_size, info.filename)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(archive: Archive, session: requests.Session, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / archive.filename
    if target.exists() and (archive.md5 is None or md5_of(target) == archive.md5):
        log.info("Already downloaded: %s", target)
        return target

    partial = target.with_suffix(target.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with session.get(archive.url, headers=headers, stream=True, timeout=60) as resp:
        if start and resp.status_code != 206:
            start = 0  # server ignored the range: restart
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0)) + start
        mode = "ab" if start else "wb"
        done, next_log = start, start
        with partial.open(mode) as f:
            for chunk in resp.iter_content(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if done >= next_log:
                    log.info("%s: %.0f / %.0f MB", archive.filename, done / 1e6, total / 1e6)
                    next_log = done + 50_000_000
    partial.replace(target)

    if archive.md5 is not None:
        got = md5_of(target)
        if got != archive.md5:
            raise RuntimeError(f"MD5 mismatch for {target}: {got} != {archive.md5}")
        log.info("MD5 ok for %s", target.name)
    return target


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    """Extract, refusing members that would land outside out_dir (zip-slip)."""
    marker = out_dir / ".extracted"
    if marker.exists():
        log.info("Already extracted: %s", out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            dest = (out_dir / info.filename).resolve()
            if not dest.is_relative_to(root):
                raise RuntimeError(f"Unsafe path in archive: {info.filename}")
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    marker.write_text(zip_path.name)
    log.info("Extracted %s -> %s", zip_path.name, out_dir)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(ARCHIVES), action="append", help="dataset(s) to fetch")
    parser.add_argument("--list", choices=sorted(ARCHIVES), help="list archive members remotely and exit")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args(argv)

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    if args.list:
        for archive in ARCHIVES[args.list]:
            list_remote(archive, session)
        return 0

    for name in args.only or sorted(ARCHIVES):
        for archive in ARCHIVES[name]:
            zip_path = download(archive, session, DATASETS_DIR / "_archives")
            if not args.no_extract:
                safe_extract(zip_path, DATASETS_DIR / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
