# Pack Reader

**One photo of a package in, a verdict out: decodes the barcode, identifies the product, reads the
printed expiry date (OCR first, vision LLM only when OCR fails) and sorts it with YAML rules.**

![Demo GIF placeholder](docs/demo.gif)
<!-- Record a short GIF of app.py and save it as docs/demo.gif -->

## The problem

On a packing line, or at a returns desk, someone has to check that each package is the right
product and that its date code is valid. Barcodes are easy for machines; printed date codes
(dot-matrix, inkjet, embossed, on curved and shiny packaging) are not. Pack Reader combines a
classic barcode decoder, a product database, OCR with an OpenCV retry pass, and a vision LLM as a
last resort, and turns the facts into one of three outcomes (default "factory line check"):

| Outcome | When |
|---|---|
| **Pass** | right product for this run, valid date |
| **Reject** | wrong product for this run, or expired |
| **Manual check** | barcode or date unreadable |

Every result carries a human-readable reason, which path read the date (OCR or vision LLM), and
per-stage timings.

## Architecture

```mermaid
flowchart LR
    A["Photo(s)<br/>front / back"] --> B["Barcode<br/>zxing-cpp + retry ladder"]
    B --> C{"Open Food Facts<br/>lookup"}
    C <--> K[("SQLite cache")]
    A --> D["OCR pass 1<br/>EasyOCR"]
    D --> E{"Date passes<br/>format check?"}
    E -- no --> F["OCR pass 2<br/>CLAHE, adaptive threshold,<br/>morphological closing"]
    F --> G{"Passes?"}
    G -- no --> H["Vision LLM<br/>structured JSON"]
    H --> I["Same format check<br/>in code"]
    E -- yes --> R
    G -- yes --> R
    I --> R["YAML rules<br/>first match wins"]
    C --> R
    R --> O["Category + reason<br/>+ timings"]
```

## Quickstart

Python 3.11+, CPU only.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt   # tests: pip install -r requirements-dev.txt
cp .env.example .env              # then set OPENAI_API_KEY and PACK_READER_CONTACT
```

The first OCR run downloads the EasyOCR models (~100 MB).

**CLI**

```bash
python -m pack_reader inspect photo.jpg --rules rules/factory.yaml --expected 3017620422003
python -m pack_reader inspect front.jpg back.jpg --rules rules/expiry.yaml --json
python -m pack_reader inspect photo.jpg --expected 3017620422003 --vlm-all --annotate out.jpg
```

Output format (timings are per run, so they are left out here):

```
Pass: Right product (3017620422003), valid until 2027-05-12
  barcode  3017620422003  product Nutella
  expiry   2027-05-12  via ocr (OCR pass 1)
  timings  barcode <ms>  lookup <ms>  ocr <ms>  vlm <ms>  rules <ms>  total <ms>
  VLM cost <usd>
```

Flags: `--vlm-all` (benchmark: also run the vision LLM and keep both reads), `--no-vlm`,
`--offline` (Open Food Facts from cache only), `--json`, `--annotate out.jpg`.

**Demo app**

```bash
python app.py     # http://127.0.0.1:7860
```

Upload or webcam, optional second photo, rule set, expected barcode, benchmark mode. Shows the
coloured verdict, the reason, a product card, the date and which path read it, a timings table and
the photo with the barcode and date boxes drawn on it.

**Tests and evaluation**

```bash
python -m pytest -q                              # offline; Open Food Facts and the VLM are mocked
python -I scripts/download_datasets.py           # public datasets into eval/datasets/ (git-ignored)
python -I eval/run_eval.py --workers 3 --update-readme   # part 2 OCR is slow on CPU: use parallel workers
```

## Results

Measured by `eval/run_eval.py`; the table below is rendered from `eval/results.json` only. Details,
latencies and the failure list: [eval/results.md](eval/results.md). "—" means not measured yet.

<!-- results:start -->
_From `eval/results.json`, generated 2026-12-07 13:27 UTC._

| Part | Data | Sample | Result |
|---|---|---|---|
| 1. Barcode read rate | DEAL KAIST EAN-13 (public) | 300 images | 84.0% (median 98 ms) |
| 2. Date exact match, OCR only | ExpDate Products-Real test (public) | 655 images | 55.9% (median 9,809 ms, 3 OCR processes in parallel) |
| 2. Date exact match, VLM only | same, random subset | 100 images | 81.0% |
| 2. Date exact match, OCR → VLM cascade | same subset | 100 images | 79.0%, 22.0% escalated, $0.0595 VLM cost / 1,000 images |
| 3. Category accuracy | Own photos, split `test` | — packages (2 in CSV) | —; OFF hit rate —; — escalated |
<!-- results:end -->

## Design decisions

- **OCR-first cascade.** Most date codes are read by EasyOCR in a few seconds at no cost. Only when
  the OCR date fails the format check does the pipeline try a second OCR pass (CLAHE, adaptive
  threshold, morphological closing to join dot-matrix dots, both polarities) and then the vision
  LLM. The LLM is the expensive exception, not the default.
- **Model output is re-checked by deterministic code.** The LLM must answer in a strict JSON schema,
  and its date goes through the same `passes_format_check` as OCR. A product guessed by the LLM is
  always flagged `verified=False`.
- **Rules as config, not code.** Categories and reasons live in YAML; conditions can only use a fixed
  set of facts (`barcode_read`, `barcode_in_expected`, `product_found`, `date_read`,
  `days_to_expiry`, `expired`) and simple comparisons, no `eval`. Switching use case means switching
  the file.
- **Permissive licences only.** MIT project; dependencies are MIT/BSD/Apache (EasyOCR pulls in
  `python-bidi`, LGPL, used unmodified). No Ultralytics/YOLO: it is AGPL-3.0, which would force the
  whole project, including any network service built on it, under AGPL.
- **Caching for rate limits and offline use.** Open Food Facts answers (found and not-found) are
  cached in SQLite with a timestamp; a cache hit makes no network call, an in-process limiter stays
  under 100 reads per minute, and `--offline` serves from the cache only.

More in [docs/DECISIONS.md](docs/DECISIONS.md).

## Use cases via rule files

| | Use case | Rule file | Status |
|---|---|---|---|
| A | Factory label check: right product, valid date | `rules/factory.yaml` | built |
| B | Expiry control: Fresh / Expiring soon / Expired | `rules/expiry.yaml` | built |
| C | Product-type sorting by Open Food Facts category | — | possible extension |
| D | Recall check: product + lot code against a recall list | — | possible extension |
| E | Allergen / diet screening from product data | — | possible extension |
| F | Returns triage: resell / discount / discard | — | possible extension |
| G | Label completeness: barcode, date and lot all present | — | possible extension |

C–G need new fact keys (e.g. category, lot code) added to the engine's fixed list; the rule syntax
stays the same.

## Limitations

- Still photos, not line-speed video. CPU OCR takes seconds per image.
- Open Food Facts coverage varies by country; unknown products fall back to an unverified LLM guess.
- Date formats vary widely; ambiguous numeric dates are read day-first.
- Not a certified inspection system. Treat results as decision support.

## Project layout

```
pack_reader/   config, models, barcode, lookup, preprocess, datecode, vlm, rules, pipeline, cli
rules/         factory.yaml, expiry.yaml
app.py         Gradio demo
eval/          run_eval.py, config.yaml, ground_truth.csv, results.{md,json}, failures.csv
scripts/       download_datasets.py
tests/         pytest suite (no network)
```

## Credits

- Product data: [Open Food Facts](https://world.openfoodfacts.org/), © Open Food Facts contributors,
  [ODbL](https://opendatacommons.org/licenses/odbl/1-0/).
- [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) (Apache-2.0),
  [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0),
  [OpenCV](https://opencv.org/) (Apache-2.0), [Gradio](https://www.gradio.app/) (Apache-2.0).
- Barcode evaluation data: DEAL KAIST Lab barcode dataset, Thao Do and Daeyoung Kim,
  arXiv:2102.07354 (released with their Quick Browser and Smart Inference papers). Listed as CC BY 3.0 on
  [BenSouchet/barcode-datasets](https://github.com/BenSouchet/barcode-datasets); distributed on
  [Zenodo record 13586402](https://zenodo.org/records/13586402) under CC BY 4.0.
- Date-code evaluation data: ExpDate dataset (Products-Real), from the Hugging Face repo
  [dimun/ExpirationDate](https://huggingface.co/datasets/dimun/ExpirationDate) (card licence:
  AFL-3.0). Please cite:
  > A. C. Seker and S. C. Ahn, "A generalized framework for recognition of expiration dates on
  > product packages using fully convolutional networks," *Expert Systems with Applications*,
  > p. 117310, 2022.
- Datasets are downloaded locally for evaluation and never committed or redistributed.

## Licence

[MIT](LICENSE)
