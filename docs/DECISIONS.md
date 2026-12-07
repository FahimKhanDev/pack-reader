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
- `barcode_bb.zip` holds two folders, `rec` (1,200) and `single_test` (2,000); together they are the
  3,200 EAN-13 images the dataset lists, all named by code. Part 1 samples from both.

## Vision LLM
- Default model **gpt-6-luna**: the OpenAI SDK's model list plus OpenAI's model page show it is the
  lowest-cost current model with image input and structured outputs. Prices for cost reporting
  ($0.10 / $0.50 per 1M input / output tokens) come from OpenAI's own model page, are stored in
  `eval/config.yaml` and `.env.example` with the source URL and check date, and can be overridden by env.
- Responses API with a strict JSON schema; `detail: "high"` on the (≤1024 px) images.

## Rules
- Factory rules add one rule the brief didn't list, between "barcode unreadable" and "wrong product":
  if no expected barcode is configured for the run, the package goes to **Manual check** instead of
  silently passing.
- `date_read` means a date was parsed **and** passed the format check (after the VLM fallback).
- Barcodes are compared ignoring leading zeros so UPC-A and its EAN-13 form match.

## Barcode (after part 1)
- Part 1 showed the ladder stopping on a QR code (`www.libella.de`) because any format ended the
  search. Now only a retail code ends the ladder; a non-retail code is kept as a fallback. (The
  read rate on that sample did not change: that image has no decodable EAN.)
- One "misread" in part 1 (`single_test/3848231873959.jpg`) is a dataset label error: the printed
  digits are `8 801237 813959`, which is what we decode. The metric is left strict (counted as a
  failure); Zenodo notes "not over 25 errors" in the labels.

## Evaluation
- **Part 2 ground truth** is built from the dataset's own day/month/year component transcriptions,
  not from our parser, so parser bugs can't inflate the score. Month-only labels → last day of the
  month (same convention as the parser). Images whose `exp` label has no year (10) are excluded and
  reported as unscorable.
- **Reference date for part 2.** `passes_format_check` is relative to "today"; the ExpDate photos were
  taken around 2020–2021 (labelled expiry years are mostly 2021–2023), so part 2 evaluates as of
  2021-06-30. Without this every date before 2024 would fail the check and be escalated.
- **Cascade on the VLM subset.** The VLM runs on a fixed-seed random subset (100) for cost; VLM-only,
  cascade and OCR-on-the-same-subset numbers are all reported on that subset so they are comparable.
- **OCR resolution (speed).** Profiling on an ExpDate image (14 torch threads): EasyOCR detection
  7.5 s at 1,455 px, 7.0 s at 1,280 px, 4.2 s at 1,024 px; recognition ~1.5 s. Pass 1 therefore runs
  on a 1,024 px copy (the brief allows a resized copy) and pass 2, the retry, keeps up to 1,600 px so
  small print gets more pixels when it matters. Chosen on speed alone, before any part 2 accuracy
  numbers existed.
- **Parallel OCR for part 2.** Detection scales poorly with threads (16 s with 4 threads vs 7.5 s with
  14), so several processes with few threads each give more throughput. The 655-image run uses 3
  workers × 4 threads; a first attempt with 4 × 5 oversubscribed the 14 physical cores and was
  stopped. Latency in part 2 is therefore measured under load and labelled as such; part 3 runs
  single-process. The VLM subset runs in a thread at the same time (network-bound).
- Per-image results are cached in `eval/runs/` so an interrupted run resumes and VLM calls are not
  paid twice.
