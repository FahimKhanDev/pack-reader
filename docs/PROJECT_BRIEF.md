# Build "Pack Reader": barcode + date-code verification for packaged products

You are building a small, production-minded computer-vision project in this empty repo. Read this whole brief before writing any code.

**First action:** save this brief word for word as `docs/PROJECT_BRIEF.md`. Then create a short `CLAUDE.md` at the repo root that summarises the non-negotiable requirements below and points to the brief, so future sessions get up to speed quickly.

---

## What it does

Given one photo of a packaged product (bottle, box, pouch), Pack Reader:

1. **Decodes the barcode** (no AI, classic decoding).
2. **Identifies the product** via the Open Food Facts API, with a local SQLite cache.
3. **Reads the printed expiry/date code** with OCR, and escalates to a vision LLM **only** when the OCR result fails a date-format check.
4. **Sorts the package into one of three categories** using rules from a YAML file. Default rule set ("factory line check"):
   - **Pass**: right product for this run, valid date
   - **Reject**: wrong product for this run, or expired
   - **Manual check**: barcode or date unreadable

Every result includes a human-readable reason, which path read the date (OCR or vision LLM), and per-stage timings.

---

## Non-negotiable requirements (all must be true at the end)

- Python 3.11+, CPU-only, runs on a normal laptop.
- Barcode decoding with **zxing-cpp** (`pip install zxing-cpp`, module `zxingcpp`).
- **OpenCV** preprocessing, including **thresholding** and **morphological operations**, used for real in the OCR retry path (not decorative).
- OCR with **EasyOCR**.
- Vision LLM fallback with **structured JSON output**. OpenAI by default, behind a small provider interface so Gemini can be added later.
- Product lookup via the **Open Food Facts API** with a **local cache**.
- Categories defined in **YAML rules files**, not in code. Ship two rule sets: `rules/factory.yaml` (Pass / Reject / Manual check) and `rules/expiry.yaml` (Fresh / Expiring soon / Expired). Switching use case = switching the file.
- A **Gradio** demo app.
- An **evaluation script** that produces real, measured numbers. **Never invent, estimate or hard-code metrics anywhere, README included.** If a number hasn't been measured, leave the cell as "—".
- MIT licence. Permissively licensed dependencies only. **Do not use Ultralytics/YOLO** (AGPL) in this project.
- No secrets in the repo: API keys via environment variables, `.env.example` committed, `.env` git-ignored.

---

## Repo layout

```
pack-reader/
  pack_reader/
    __init__.py
    config.py        # env vars, paths, thresholds
    models.py        # dataclasses: BarcodeResult, Product, DateResult, InspectionResult
    barcode.py
    lookup.py
    preprocess.py    # OpenCV helpers
    datecode.py      # OCR + date parsing + format check
    vlm.py           # vision LLM fallback (provider interface)
    rules.py         # YAML rule engine
    pipeline.py      # orchestrates stages, records timings
    cli.py           # python -m pack_reader ...
  rules/
    factory.yaml
    expiry.yaml
  app.py             # Gradio demo
  eval/
    ground_truth.csv # template only; I fill it in for my own photos
    config.yaml      # expected barcode(s) for the factory run, rules file, sample sizes
    run_eval.py      # runs all three evaluation parts (see below)
    datasets/        # downloaded public datasets (git-ignored, never committed)
  scripts/
    download_datasets.py
  data/
    samples/         # a few demo photos (I will add)
    photos/          # my own end-to-end photos (I will add)
  tests/
  docs/
  README.md
  LICENSE            # MIT
  requirements.txt   # pinned
  .env.example
  .gitignore
```

---

## Module specs

### barcode.py
- `read_barcode(image) -> BarcodeResult` using `zxingcpp.read_barcodes`. Check the installed zxing-cpp version's API before writing code.
- Retry ladder, stop at the first success: (1) raw image, (2) grayscale + CLAHE, (3) 2x upscale, (4) sharpen. Record which attempt succeeded and the barcode format.
- When several codes are found, prefer retail formats (EAN-13, EAN-8, UPC-A, UPC-E).
- Return the barcode's position (polygon) so the demo can draw it.

### lookup.py
- `GET https://world.openfoodfacts.org/api/v2/product/{barcode}` with `fields=code,product_name,brands,categories_tags,quantity`.
- Always send a custom User-Agent: `PackReader/0.1 (<contact from env PACK_READER_CONTACT>)`. Respect their limit of 100 product reads per minute.
- SQLite cache keyed by barcode, including **negative results** (not found), with a timestamp. A cache hit makes no network call.
- Timeout about 5 s. On network failure return a `lookup_unavailable` status instead of crashing. Support an offline mode (cache only).
- Credit Open Food Facts in the README (their data is under the ODbL licence).

### preprocess.py + datecode.py (the hardest part; spend time here)
- Load the EasyOCR reader once (`['en']`, `gpu=False`).
- **Pass 1:** OCR the image (a resized copy is fine).
- **Pass 2** (only if pass 1 gives no valid date): grayscale → CLAHE → adaptive threshold → **morphological closing** with a small kernel to join dot-matrix/inkjet dots → OCR again. Also try the inverted image. Record which pass worked.
- Date extraction:
  - Normalise common OCR confusions inside numeric tokens (O→0, I/l→1, S→5, B→8, Z→2).
  - Recognise labels: EXP, EXPIRY, EXP DATE, BB, BBE, BEST BEFORE, USE BY, and manufacture labels MFG, MFD, PKD, PROD. Many packages print both MFG and EXP: **always pick EXP, never MFG**. If two unlabelled dates exist, take the later one and mark confidence low.
  - Formats: dd/mm/yyyy, dd-mm-yy, dd.mm.yyyy, yyyy-mm-dd, mm/yyyy, mm/yy, "12 DEC 2027", "DEC 2027", "DEC-27". Parse day-first. A month-only date means the **last day** of that month.
  - `passes_format_check(date)`: parsed successfully and the year is between (this year − 2) and (this year + 6).
- Output `DateResult(date, raw_text, label, confidence, source="ocr", ocr_pass, passed_check, bbox)`.

### vlm.py
- Called only when the OCR date fails `passes_format_check`, or when the barcode isn't found in Open Food Facts (see below). A benchmark flag (`--vlm-all`) runs it on every image so it can be compared with OCR.
- Provider interface; implement OpenAI first (`OPENAI_API_KEY`). Model name from env `PACK_READER_VLM_MODEL`: use a current, low-cost, vision-capable model, and check the OpenAI docs or SDK for current model names instead of guessing.
- Downscale images (long side about 1024 px) before sending.
- Structured output (JSON schema): `{expiry_date: "YYYY-MM-DD" | null, raw_text: string, label: string | null, lot_code: string | null, readable: boolean}`. Run the returned date through the **same** `passes_format_check`: the model's output is checked by code too.
- Product fallback when the barcode isn't in Open Food Facts: `{product_name, brand, category_guess}`, always flagged `verified=False`.
- Log latency and token usage per call. Compute cost from per-token prices set in config/env (no hard-coded price guesses).

### rules.py + YAML files
- Small rule engine: ordered rules, first match wins. Conditions may only use a fixed set of fact keys (no `eval`, no arbitrary expressions): `barcode_read`, `barcode_in_expected`, `product_found`, `date_read`, `days_to_expiry`, `expired`.
- Each rule outputs a category and a reason template, e.g. `"Expired on {expiry_date}"`.
- `rules/factory.yaml`, in this order:
  1. barcode not read → **Manual check** ("Barcode unreadable")
  2. barcode not in the expected list for this run → **Reject** ("Wrong product: {barcode} is not {expected}")
  3. date not read → **Manual check** ("Date code unreadable")
  4. expired → **Reject** ("Expired on {expiry_date}")
  5. otherwise → **Pass**
- `rules/expiry.yaml`: **Expired** (days < 0) / **Expiring soon** (days ≤ `expiring_soon_days`, default 30) / **Fresh**. Date unreadable → Manual check, documented as the fallback.
- The expected barcode(s) for the factory run come from the CLI/app input, falling back to the YAML.

### pipeline.py + cli.py
- `inspect(images, rules_path, expected_barcodes=None, vlm_mode="fallback") -> InspectionResult`, where `images` is one image or two (e.g. front and back of the same package). On many real products the barcode and the date code are on different sides, so search for the barcode and the date across all given images.
- `InspectionResult` is JSON-serialisable: category, reason, barcode, product (+ verified flag), date + source (ocr/vlm) + OCR pass, per-stage timings in ms (barcode, lookup, ocr, vlm, rules, total), vlm_cost.
- CLI: `python -m pack_reader inspect photo.jpg --rules rules/factory.yaml --expected 1234567890123 [--vlm-all] [--json]`

### app.py (Gradio)
- Inputs: image (upload or webcam), rule-set dropdown (factory / expiry), expected-barcode textbox, "benchmark mode" checkbox.
- Outputs: large category label with colour (Pass green, Reject red, Manual check amber), the reason, a product card, the date and which path read it, a timings table, and an annotated image (barcode polygon and OCR date box drawn with OpenCV).
- Use 3–4 example images from `data/samples/` once I add them.

### Evaluation: three parts, public data first

No single public dataset has barcode + expiry date + product match on the same image, so the evaluation has three parts. Public datasets make parts 1 and 2 reproducible by anyone.

`scripts/download_datasets.py` downloads public data into `eval/datasets/` (git-ignored). **Never commit dataset images.** Before writing any loader, open and inspect the actual annotation files; don't assume a format.

**Part 1: barcode reading (public).** Use the DEAL KAIST Lab EAN-13 barcode dataset (Do & Kim, arXiv:2102.07354, CC BY 3.0). In that dataset the ground-truth code is the first 13 characters of each filename. Get the download link from https://github.com/BenSouchet/barcode-datasets. Evaluate a random sample (size in `eval/config.yaml`, default 300, fixed seed). Metric: read rate (decoded code == ground truth) and which retry attempt succeeded.

**Part 2: date-code reading, OCR vs vision LLM (public).** Use the ExpDate dataset (Seker & Ahn, "A generalized framework for recognition of expiration dates on product packages using fully convolutional networks", Expert Systems with Applications, 2022). Download `Products-Real.zip` directly from the Hugging Face repo `dimun/ExpirationDate`. **Do not run that repo's dataset loading script**; download the zip and parse the annotation files yourself. In the Products-Real test set, expiration dates are labelled with class `exp` and include a transcription. Metric: exact date match after normalising both sides to YYYY-MM-DD, for OCR only, VLM only and the OCR→VLM cascade. Run OCR on the whole test set. Run the VLM on a random subset (default 100, set in config) to control cost. Check the dataset's licence on its original page (https://acseker.github.io/ExpDateWebsite/) and cite the paper in the README.

**Part 3: end-to-end categories (my own photos).**
- `eval/ground_truth.csv` columns: `package_id, image_files, barcode, expiry_date, expected_category, split`. `image_files` is one or two filenames separated by `;`. `split` is `tune` or `test`. Create the file with the header and two example rows only.
- `eval/config.yaml`: the rules file and the expected barcode(s) for the factory run.
- Report on `split=test` only (I tune on `tune`). Metrics: Open Food Facts hit rate, category accuracy + confusion matrix, % escalated to the VLM.

**For all parts:** median and p90 latency per stage, and VLM cost per 1,000 images.

Write `eval/results.md` (one table per part, each stating its dataset and sample size) and `eval/results.json`, plus a failures list (file, expected vs got, reason). The README results table is filled **from results.json only**.

### tests/
- pytest, no network (mock Open Food Facts and the VLM).
- Thorough tests for date parsing: every format above, MFG vs EXP, OCR confusions, month-only → end of month, out-of-range years rejected.
- Rule engine tests for every rule in both YAML files.
- For barcode tests, generate a barcode image programmatically (e.g. with `python-barcode` as a dev-only dependency).

---

## README (portfolio quality)

1. One-line pitch + demo GIF placeholder.
2. The problem and the three outcomes.
3. Architecture diagram (Mermaid): image → barcode → lookup (cache) → OCR → [format check fails] → vision LLM → rules → category.
4. Quickstart: install, `.env`, CLI, app.
5. Results table (from the eval), stating the number of photos and the test-split size.
6. Design decisions:
   - OCR-first cascade: fast path for most packages, LLM only for the hard cases.
   - Model output is re-checked by deterministic code.
   - Rules as config, not code.
   - Permissive licences only (and why no Ultralytics).
   - Caching for rate limits and offline use.
7. Use cases via rule files (table): A. factory label check (built), B. expiry control (built), C. product-type sorting, D. recall check (product + lot code), E. allergen/diet screening, F. returns triage, G. label completeness. C–G are listed as possible extensions.
8. Limitations, stated honestly: still photos, not line-speed video; Open Food Facts coverage varies by country; date formats vary; not a certified inspection system.
9. Credits: Open Food Facts (ODbL), zxing-cpp, EasyOCR, OpenCV, Gradio, the DEAL KAIST barcode dataset (CC BY 3.0) and the ExpDate dataset (cite the paper).

---

## How to work

- Build in this order, and get each step running before starting the next: scaffold → dataset download script (start the downloads early; Products-Real is about 660 MB) → barcode + lookup + CLI → date OCR + tests → VLM fallback → rules + both YAML files → pipeline result and timings → Gradio app → eval script (parts 1 and 2 first, since they don't need my photos) → README.
- After each step, run the tests and the CLI on whatever images are in `data/samples/`. If there are none yet, use a generated barcode image and keep going.
- Keep the code simple and readable: small functions, type hints, dataclasses, logging (not prints), clear errors for unreadable images.
- The time budget is tight (about 3 hours, while I take photos in parallel). Prioritise a working end-to-end path over polish.
- Don't stop to ask me questions unless you are truly blocked. Make a sensible choice, note it in `docs/DECISIONS.md`, and continue.
- Commit after each working step with a clear message. Don't push; I'll review and push myself.
- Finish with a short summary: what works, how to run it, the part 1 and part 2 results if they ran, and what is left for me (my own photos, ground truth for part 3, API key, recording the GIF).
