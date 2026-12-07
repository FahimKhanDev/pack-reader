# Decisions

Choices made while building, with the reason. Newest at the bottom of each section.

## Environment
- **Python 3.11 venv** (`.venv`). The machine has 3.11 and 3.13; 3.11 is the brief's floor and the
  safest target for torch/EasyOCR wheels.
- **OS certificate store via `truststore`.** On this machine an antivirus inspects TLS, so certifi's
  bundle fails (`CERTIFICATE_VERIFY_FAILED`) for pip, Open Food Facts, Zenodo, Hugging Face and the
  EasyOCR model download. `pack_reader.config` calls `truststore.inject_into_ssl()` at import (MIT,
  same approach pip uses). Opt out with `PACK_READER_SYSTEM_CERTS=0`.
- **opencv-python-headless** rather than `opencv-python`: EasyOCR already depends on headless, and
  having both installed breaks `cv2`. Drawing for the demo uses OpenCV primitives, so no GUI is needed.

## Licences
- Transitive dependency scan (no GPL/AGPL): `python-bidi` (LGPL-3.0, pulled in by EasyOCR, used
  unmodified as an imported library), `certifi`, `tqdm`, `orjson` (MPL-2.0, file-level copyleft,
  unmodified). Everything else is MIT/BSD/Apache/HPND. No Ultralytics/YOLO anywhere.

## Barcode
- zxing-cpp 3.2.1 accepts BGR numpy arrays directly, so the "raw" rung passes the photo unchanged.
- Ladder rungs 3 and 4 build on the CLAHE image (upscale CLAHE 2x, then sharpen the upscaled image);
  polygons are mapped back to original-image coordinates.

## Open Food Facts
- Cache TTL: found products 30 days, not-found 7 days (products get added). Offline mode ignores the
  TTL and serves whatever is cached. `lookup_unavailable` (network errors, HTTP ≠ 200/404) is never
  cached so the next run retries.
- Rate limit: in-process sliding window, 100 reads per 60 s.

## Date reading
- **Morphology polarity.** Closing joins *white* regions, so the text is made the white foreground
  (`THRESH_BINARY_INV` for dark ink) before `MORPH_CLOSE`, then flipped back to dark-on-white for
  OCR. The "inverted" variant does the same for light ink on dark packaging. Closing on the
  un-inverted threshold would erase dot-matrix dots instead of joining them.
- **Label assignment** uses reading order with a FIFO queue of pending labels, so both
  `MFG 01/25 EXP 12/26` and a header row `MFG EXP` above `01/25 12/26` map correctly.
- **Selection.** EXP-labelled dates win; MFG-labelled dates are never returned. With no EXP label,
  one unlabelled date gets confidence ×0.8; two or more → the later one, confidence capped at 0.4
  ("low"). Within the chosen pool, dates that pass the format check are preferred (so a price such as
  `1.99` parsed as 01/2099 does not beat a real date); if none pass, the result is returned with
  `passed_check=False`, which triggers the VLM.
- **Day-first, with a fallback.** If day-first is impossible (`05/25/2027`), month-first is used and
  confidence is multiplied by 0.6.
- OCR confusion fixes only touch character runs that already contain a real digit, after splitting
  month names and labels off adjacent digits (`12OCT2027`, `BB12/27`), so words are not corrupted.
- Extra formats beyond the brief: `yyyy.mm.dd`, `yyyy.mm`, compact `yyyymmdd`, full month names.

## Datasets
- **DEAL KAIST barcode dataset.** The download link listed on BenSouchet/barcode-datasets
  (`resl.kaist.ac.kr/doc/datasets`) now redirects to a KAIST page that points to Zenodo record
  13586402. We use `barcode_bb.zip` from there (3,200 EAN-13 JPGs in `barcode_bb/rec/`, named by
  code, MD5-verified). Licence: CC BY 4.0 on Zenodo (the GitHub list says CC BY 3.0); we cite both.
- **ExpDate.** `Products-Real.zip` is downloaded directly from the Hugging Face repo
  `dimun/ExpirationDate`; the repo's loader script is never run. The original project site
  (acseker.github.io/ExpDateWebsite) returned HTTP 404 on 2026-12-07, so its licence text could not
  be read there; the Hugging Face card lists AFL-3.0. We only download it for local evaluation and
  never redistribute images.
- Archive contents were inspected remotely (HTTP range requests on the zip central directory,
  `download_datasets.py --list`) before writing loaders.
