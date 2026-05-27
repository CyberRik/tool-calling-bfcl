# xLAM Dataset Integration

Minimal scaffolding for auditing and controlled experiments with
[Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k).

**Status: staging only.** xLAM is downloaded to a separate directory and
does NOT enter the training pipeline until you explicitly copy it. Nothing
in the training core, masking logic, or BFCL evaluation reads the `xlam`
config block or the `data/xlam/` directory.

---

## Dataset overview

| Property | Value |
|----------|-------|
| HuggingFace ID | `Salesforce/xlam-function-calling-60k` |
| Size | ~60,000 rows (train split only) |
| Format | JSONL: each row has `query`, `tools`, `answers` (all JSON-encoded strings) |
| Turns | Single-turn only (user query + assistant tool calls; no tool results) |
| Tool schema | Flat Python-style types (`int`, `str`, `list`) - converted at preprocess time |

Raw row structure:

```json
{
  "query": "natural language user request",
  "tools": "[{\"name\": \"fn\", \"description\": \"...\", \"parameters\": {...}}, ...]",
  "answers": "[{\"name\": \"fn\", \"arguments\": {\"key\": \"value\"}}, ...]"
}
```

Note: both `tools` and `answers` are **JSON-encoded strings**, not nested objects.

---

## Storage layout

```
data/
  xlam/
    raw/
      xlam-function-calling-60k.jsonl   <- written by download_xlam.py
  train/
    raw/                                <- current training sources (unchanged)
    processed/
      train.jsonl
```

The `data/xlam/` directory is entirely separate from `data/train/raw/`. The
preprocess pipeline only reads `data/train/raw/*.jsonl`, so xLAM cannot enter
training by accident.

HuggingFace download cache: controlled by `HF_HOME` (set in `.env`; defaults
to `~/.cache/huggingface`). The HF cache is separate from the JSONL export.

---

## Windows setup notes

- `make` is not available in PowerShell. Use `.\scripts\download_xlam.ps1` instead.
- If `pip install -r requirements.txt` fails (often `bfcl-eval` / `numpy` on Python 3.13),
  install only what xLAM needs:

  ```powershell
  python -m pip install -r requirements-xlam.txt
  ```

- The download script only needs `datasets`, `huggingface-hub`, `python-dotenv`, and `typer`.

## HuggingFace access (required)

xLAM is a **gated** dataset. You need **both**:

1. A token in `.env` (`HUGGINGFACE_TOKEN=hf_...`)
2. Your HF account on the dataset **authorized list** (accept/request access on the dataset page)

Setting the token alone is not enough. If download fails with "not in the authorized list":

1. Open [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) while logged in as the **same user** that owns the token.
2. Click **Agree and access repository** (or **Request access** and wait for approval).
3. Re-run `.\scripts\download_xlam.ps1`.

The script now prints `HuggingFace token OK (user: ...)` then checks access to the actual data file (not just the public README).

## How to download

```bash
# Linux / macOS (Makefile):
make download-xlam

# Windows PowerShell (make is usually not installed):
.\scripts\download_xlam.ps1

# Any OS (direct):
python scripts/download_xlam.py

# Quick sanity sample (first 500 rows only):
python scripts/download_xlam.py --limit 500

# Force re-download if file already exists:
python scripts/download_xlam.py --force

# Custom output path:
python scripts/download_xlam.py --out /my/path/xlam.jsonl
```

The script is idempotent: it exits early if the file already exists unless
`--force` is passed. Progress is printed every 5,000 rows.

---

## How to inspect raw samples

```bash
# Linux / macOS:
make inspect-xlam

# Windows PowerShell:
.\scripts\inspect_xlam.ps1

# Any OS (5 samples + stats over all rows):
python scripts/inspect_xlam.py

# More samples:
python scripts/inspect_xlam.py --n 10

# Stats only (no sample printing):
python scripts/inspect_xlam.py --stats-only

# Stream directly from HuggingFace (no local JSONL needed):
python scripts/inspect_xlam.py --source hf

# Scan only the first 1000 rows for quick stats:
python scripts/inspect_xlam.py --max-rows 1000
```

The inspector prints:
1. Raw row schema (field names, Python types, whether values are JSON strings)
2. N sample rows with query, parsed tools, and parsed answers
3. Aggregate statistics: single vs multi-call counts, character-length
   percentiles (p25/p50/p75/p90/p99) for query, tools, answers, and total
4. Estimated token length (chars / 4 approximation, no tokenizer required)

---

## Format conversion (already implemented)

`_convert_xlam()` in `src/toolcall_lm/data/preprocess.py` handles the
conversion from raw xLAM format to the unified OpenAI-schema. It:

- Parses the JSON-string `tools` field into structured ToolSpec objects
- Converts Python type names (`int`, `str`, `list`, etc.) to JSON Schema types
- Parses the JSON-string `answers` field into `tool_calls` with string `arguments`
- Synthesises deterministic `tool_call_id` values (`call_0`, `call_1`, ...)
- Raises `ValueError` on rows with empty `answers` (dropped by preprocess stats)

The converter is dispatched automatically by `_normalize_row()` when a row
has both `query` and `answers` keys. No changes to `preprocess.py` are needed.

---

## How to enable xLAM in training

This is a **manual, audited promotion** workflow. Do not automate it until
you have inspected the conversion output.

```bash
# Step 1: Download
make download-xlam

# Step 2: Audit raw samples
make inspect-xlam

# Step 3: Copy to training raw directory
cp data/xlam/raw/xlam-function-calling-60k.jsonl data/train/raw/xlam.jsonl

# Step 4: Run preprocess (conversion happens here)
make preprocess

# Step 5: Audit converted examples
make inspect

# Step 6: If satisfied, train as normal
make train
```

To remove xLAM from training without re-preprocessing:
```bash
rm data/train/raw/xlam.jsonl
make preprocess
```

---

## Config block

`configs/base.yaml` contains an `xlam:` block for reference:

```yaml
xlam:
  hf_dataset: "Salesforce/xlam-function-calling-60k"
  raw_cache: ./data/xlam/raw/xlam-function-calling-60k.jsonl
  enabled: false
```

`enabled: false` is a documentation flag only. It is not wired to any training
or preprocessing logic. Presence or absence of `xlam.jsonl` in `data/train/raw/`
is the actual gate.

`raw_cache` is read by `scripts/download_xlam.py` to determine the output path.
Override it on the CLI with `--out` if needed.

---

## Files changed

| File | Change type | Purpose |
|------|-------------|---------|
| `scripts/download_xlam.py` | new | Download xLAM; write to `data/xlam/raw/` |
| `scripts/inspect_xlam.py` | new | Inspect raw format; print stats |
| `configs/base.yaml` | additive | `xlam:` config block (no training impact) |
| `Makefile` | additive | `download-xlam` and `inspect-xlam` targets |
| `docs/XLAM_INTEGRATION.md` | new | This document |

### Files NOT changed

`preprocess.py`, `dataset.py`, `masking.py`, `schema.py`, `trainer.py`,
`bfcl_runner.py`, `inference/`, `validators/`, all test files.

---

## Assumptions about dataset format

1. The HuggingFace `train` split contains all ~60k rows (there is no separate
   `test` split in the public release).
2. `tools` and `answers` are always JSON-encoded strings (not nested objects).
   The downloader writes them as-is; `_convert_xlam()` handles the parsing.
3. All examples are single-turn (no tool results, no multi-turn conversation).
   This means xLAM contributes 0 multi-turn signal - useful for single-call
   calibration but not for multi-turn stability research.
4. Some rows may have `answers: "[]"` (empty). These are dropped by
   `_convert_xlam()` with a `ValueError` and counted in the preprocess stats
   under `rejection_reasons`.
5. Parameter types use Python names (`int`, `str`, `list`, `dict`, `bool`).
   The converter maps them to JSON Schema types.
