# Pack Reader — notes for Claude sessions

Full spec: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md) (read it before large changes).
Choices made along the way: [docs/DECISIONS.md](docs/DECISIONS.md).

One photo (or front + back) of a packaged product → barcode (zxing-cpp) → Open Food Facts lookup
(SQLite cache) → date code via EasyOCR, escalating to a vision LLM only when the OCR date fails
`passes_format_check` → YAML rules → category + reason + which path read the date + per-stage timings.

## Non-negotiables
- Python 3.11+, CPU-only. Use the repo venv: `.venv\Scripts\python.exe`.
- Barcode: **zxing-cpp** (`zxingcpp`). OCR: **EasyOCR** (`['en']`, `gpu=False`, loaded once).
- **OpenCV** thresholding + morphological closing are used for real in OCR pass 2 (`preprocess.py`).
- Vision LLM: structured JSON output, OpenAI by default behind a provider interface (Gemini later).
  The model's date goes through the **same** `passes_format_check` as OCR.
- Open Food Facts API with a SQLite cache (negative results cached too, offline mode supported).
- Categories live in **YAML** (`rules/factory.yaml`, `rules/expiry.yaml`), never in code. Rule
  conditions use only the fixed fact keys: `barcode_read`, `barcode_in_expected`, `product_found`,
  `date_read`, `days_to_expiry`, `expired`. No `eval`.
- Gradio demo in `app.py`.
- **Never invent, estimate or hard-code metrics** (README included). Unmeasured → "—". The README
  results table is filled from `eval/results.json` only.
- MIT licence, permissive deps only. **No Ultralytics/YOLO** (AGPL).
- No secrets in the repo: keys via env vars, `.env.example` committed, `.env` ignored.
- Never commit dataset images (`eval/datasets/` is ignored).

## Working conventions
- Tests: `.venv\Scripts\python.exe -m pytest -q` — no network (mock Open Food Facts and the VLM).
- CLI: `.venv\Scripts\python.exe -m pack_reader inspect photo.jpg --rules rules/factory.yaml --expected 1234567890123 --json`
- App: `.venv\Scripts\python.exe app.py` (or the `pack-reader-app` entry in `.claude/launch.json`).
- Datasets: `.venv\Scripts\python.exe -I scripts\download_datasets.py` → `eval/datasets/` (ignored).
- Eval: `.venv\Scripts\python.exe -I eval\run_eval.py --workers 3 --update-readme`; per-image results
  are cached in `eval/runs/` (use `--fresh` after changing OCR/parsing code). Part 2 OCR on the
  full ExpDate test set is slow on CPU (EasyOCR detection is several seconds per image).
- Small functions, type hints, dataclasses, `logging` (not `print`) in library code.
- Commit after each working step; never push (the user pushes).
- Don't stop to ask unless truly blocked; record the choice in `docs/DECISIONS.md`.
