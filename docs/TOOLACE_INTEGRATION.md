# ToolACE Dataset Integration

Minimal scaffolding for auditing and controlled experiments with
[Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE).

**Status: staging only.** ToolACE is downloaded to a separate directory and
does NOT enter the training pipeline until you explicitly copy it. Nothing in
the training core, masking logic, or BFCL evaluation reads the `toolace` config
block or the `data/toolace/` directory.

---

## Dataset overview

| Property | Value |
|----------|-------|
| HuggingFace ID | `Team-ACE/ToolACE` |
| License | Apache 2.0 |
| Gated | No - public download, no token required |
| Rows | 11,300 |
| Format | JSON array: each row has `system` + `conversations` |
| Download file | `data.json` (single JSON array, ~35 MB) |
| Max turn depth | 12 turns |
| Tool-call syntax | Python-style: `[FuncName(param=value, ...)]` |

Raw row structure:

```json
{
  "system": "You are an expert in composing functions ... Here is a list of functions in JSON format ...\n[{\"name\": \"...\", ...}]",
  "conversations": [
    {"from": "user",      "value": "natural language request"},
    {"from": "assistant", "value": "[FunctionName(param=\"value\")]"},
    {"from": "tool",      "value": "[{\"name\": \"FunctionName\", \"results\": {...}}]"},
    {"from": "assistant", "value": "natural language response after tool result"}
  ]
}
```

Role values observed: `user`, `assistant`, `tool`.

---

## Storage layout

```
data/
  toolace/
    raw/
      toolace.jsonl           <- written by download_toolace.py (verbatim, no normalization)
  xlam/
    raw/
      xlam-function-calling-60k.jsonl
  train/
    raw/                      <- current training sources (unchanged by download)
    processed/
      train.jsonl
```

`data/toolace/` is entirely separate from `data/train/raw/`. The preprocess
pipeline reads only `data/train/raw/*.jsonl`, so ToolACE cannot enter training
by accident.

HuggingFace cache: controlled by `HF_HOME` in `.env` (defaults to `.hf_cache`).

---

## Measured distribution (as of download, full 11,300 rows)

```
Total trajectories   : 11,300
Has tool results     : 797   (7.1%)
Has asst continuation: 797   (7.1%)
Parallel tool calls  : 4,154 (36.8%)

Turn depth:
  2 turns  : 10,500 (92.9%)   <- single user-assistant exchange (no reinjection)
  4 turns  : 6     (0.1%)
  5-8 turns: 494   (4.4%)
  9-12 turns: 300  (2.7%)

Tool calls per trajectory:
  median 1,  p75 2,  p90 4,  max 12

Estimated tokens per trajectory (chars/4 approximation):
  median 647,  p90 1163,  p99 1962,  max 3905
  > 4096 tokens: 0 rows  (no context-length truncation risk at max_seq_length=4096)
```

---

## Immediately obvious distribution risks

**RISK 1 - sparse tool-result reinjection:** Only 7.1% of rows contain tool
result turns. The multi-turn reinjection training signal is heavily concentrated
in the 797 deep-trajectory rows. If you want to use ToolACE specifically for
multi-turn stability research, filter to these rows before training.

**RISK 2 - mostly single-turn:** 92.9% of trajectories are 2-turn
(user->assistant only). ToolACE's multi-turn capability is real but uncommon
in this release. The dataset behaves more like a single-turn tool-call dataset
than a multi-turn agent dataset in practice.

**NOTE - parallel calls:** 36.8% of rows have parallel (multi-call) assistant
turns. This is significantly higher than xLAM. The existing `_convert_toolace()`
converter in `preprocess.py` handles this correctly.

---

## Format conversion (already implemented)

`_convert_toolace()` in `src/toolcall_lm/data/preprocess.py` handles the
conversion from raw ToolACE format to the unified OpenAI schema. It:

- Parses the JSON tool list embedded in the system prompt
- Strips the tool list from the system text (so it is not double-injected at
  tokenization time when `apply_chat_template` renders the `tools=` kwarg)
- Converts Python-style call strings (`[FuncName(k=v)]`) to structured
  `tool_calls` objects with string `arguments`
- Matches tool result turns to the preceding assistant call via `tool_call_id`
- Drops examples with unsupported `=>` / `|` call syntax (counted in stats)

The converter is dispatched automatically by `_normalize_row()` when a row has
`conversations` AND its system prompt contains the ToolACE tool-list prefix.

---

## How to download

```bash
# Linux / macOS:
make download-toolace

# Windows PowerShell:
.\scripts\download_toolace.ps1

# Any OS (direct):
python scripts/download_toolace.py
```

No HuggingFace token required (public dataset). The script:
- Downloads `data.json` from the HuggingFace Hub (cached in `HF_HOME`)
- Converts the JSON array to JSONL verbatim (no normalization)
- Exits early if `data/toolace/raw/toolace.jsonl` already exists

Quick sanity sample (first 200 rows):
```powershell
python scripts/download_toolace.py --limit 200
```

---

## How to inspect raw trajectories

```bash
# Linux / macOS:
make inspect-toolace

# Windows PowerShell:
.\scripts\inspect_toolace.ps1

# Default (5 samples + full stats):
python scripts/inspect_toolace.py

# More samples:
python scripts/inspect_toolace.py --n 10

# Stats only (no sample printing):
python scripts/inspect_toolace.py --stats-only

# Only show long trajectories:
python scripts/inspect_toolace.py --min-turns 8 --n 5

# Full content of the deepest trajectories:
python scripts/inspect_toolace.py --deep

# Quick scan (first 1000 rows):
python scripts/inspect_toolace.py --max-rows 1000 --stats-only
```

The inspector prints:
1. Raw row schema (field names, types)
2. Conversation turn schema
3. N sample trajectories with full role/value rendering
4. Aggregate statistics: turn depth distribution, role counts, tool call counts,
   parallel call fraction, tool-result reinjection fraction
5. Percentile tables: depth, tool calls, system size, total chars, estimated tokens
6. Context-length risk bands (> 4096 / 8192 / 16384 tokens)
7. Immediately obvious distribution risks

## How to print long trajectories

```powershell
# Show the 3 deepest trajectories in full:
python scripts/inspect_toolace.py --deep

# Filter by minimum turns then show samples:
python scripts/inspect_toolace.py --min-turns 8 --n 10

# Windows:
.\scripts\inspect_toolace.ps1 -MinTurns 8 -N 10
.\scripts\inspect_toolace.ps1 -Deep
```

## How to measure token/context statistics

The inspector always prints token statistics as part of aggregate stats:

```powershell
python scripts/inspect_toolace.py --stats-only
```

Key output sections:
- "Estimated tokens per trajectory (chars/4)" - percentile table
- "Context-length risk bands" - how many rows exceed 4096/8192/16384 tokens
- "Tool calls per trajectory" - parallel call distribution

For a quick scan on a subset:
```powershell
python scripts/inspect_toolace.py --max-rows 500 --stats-only
```

---

## How to enable ToolACE in training

Manual, audited promotion workflow - do not automate before inspecting.

```bash
# Step 1: Download
python scripts/download_toolace.py

# Step 2: Audit trajectories
python scripts/inspect_toolace.py --stats-only
python scripts/inspect_toolace.py --deep              # read the deep trajectories
python scripts/inspect_toolace.py --min-turns 6 --n 5 # read multi-turn examples

# Step 3 (optional): filter before promoting - for multi-turn-only training:
#   Only rows with tool results have genuine multi-turn signal.
#   You can filter manually or use a small script before copying.

# Step 4: Copy to training raw directory
cp data/toolace/raw/toolace.jsonl data/train/raw/toolace.jsonl

# Step 5: Re-run preprocess
python scripts/preprocess_data.py --config configs/base.yaml

# Step 6: Audit converted output
python scripts/inspect_data.py --config configs/base.yaml --n 5

# Step 7: If satisfied, train as normal
python scripts/train.py --config configs/train_lora_bf16.yaml
```

To remove ToolACE from training:
```bash
rm data/train/raw/toolace.jsonl
python scripts/preprocess_data.py --config configs/base.yaml
```

---

## Config block

`configs/base.yaml` contains a `toolace:` block for reference:

```yaml
toolace:
  hf_dataset: "Team-ACE/ToolACE"
  raw_cache: ./data/toolace/raw/toolace.jsonl
  enabled: false
```

`enabled: false` is a documentation flag only. Presence or absence of
`toolace.jsonl` in `data/train/raw/` is the actual gate for training inclusion.

`raw_cache` is read by `scripts/download_toolace.py` to determine the output
path. Override on the CLI with `--out` if needed.

---

## Files changed

| File | Change type | Purpose |
|------|-------------|---------|
| `scripts/download_toolace.py` | new | Download ToolACE; write to `data/toolace/raw/` |
| `scripts/inspect_toolace.py` | new | Inspect raw trajectories; print depth/context stats |
| `scripts/download_toolace.ps1` | new | Windows PowerShell wrapper for download |
| `scripts/inspect_toolace.ps1` | new | Windows PowerShell wrapper for inspect |
| `configs/base.yaml` | additive | `toolace:` config block (no training impact) |
| `Makefile` | additive | `download-toolace` and `inspect-toolace` targets |
| `docs/TOOLACE_INTEGRATION.md` | new | This document |

### Files NOT changed

`preprocess.py`, `dataset.py`, `masking.py`, `schema.py`, `trainer.py`,
`bfcl_runner.py`, `inference/`, `validators/`, all test files,
`scripts/download_xlam.py`, `scripts/inspect_xlam.py`.

---

## Assumptions about dataset format

1. The Hub file `data.json` is a JSON array of 11,300 objects.
2. Each object has exactly two top-level keys: `system` and `conversations`.
3. `conversations` is a list of `{"from": role, "value": text}` dicts.
4. Roles are `user`, `assistant`, `tool` (no `system` role inside conversations).
5. Assistant tool-call turns use Python-style syntax: `[FuncName(k=v, k2=v2)]`.
   Multi-call turns use a comma-separated list inside the brackets.
6. Tool result turns contain a JSON string: `[{"name": ..., "results": {...}}]`.
7. The tool list is embedded in `system` after the prefix
   "Here is a list of functions in JSON format that you can invoke:".
8. Some rows use unsupported `=>` / `|` syntax in tool calls; these are dropped
   by `_convert_toolace()` with a `ValueError` during preprocessing.
9. No explicit train/test split in the public release; all 11,300 rows are in
   one file.
