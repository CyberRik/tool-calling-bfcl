# EXP4 Overlong Pre-pass Validation

**Date:** 2026-06-11
**Blocker:** #2 of the EXP4 Unsloth migration
**Script under test:** `scripts/prepare_exp4_blend.py`
**Tokenizer:** `Qwen/Qwen3-8B` (real chat template; `tools=...`, `enable_thinking=False`)

---

## Purpose

Unsloth/TRL truncate at `max_seq_length` with a blind right-cut. Audited on the
real template, long ToolMind rows have their **final assistant target beyond the
cut**, so a blind cut would train on a window with no target / a bisected
`<tool_call>` → silent BFCL-multiturn / TauBench degradation. The pre-pass runs
**turn-aware** truncation (`truncate_to_max_length`) offline so every row reaches
the trainer already `<= max_seq_length`, with the final assistant target and
JSON/EOS integrity preserved.

This doc validates the script end-to-end on the available **local** datasets. The
production blend (50k, incl. remote Clarify/StopLoop/Abstain) is assembled on the
GB10 box; the same command runs there (see "Production run").

---

## Result — full run on the local 40k EXP4 proxy @ 16384

Input: `data/train/processed/exp4_40k_merged.jsonl` (40,000 rows = 30k base + 10k
ToolMind blend), cap = 16384.

| Metric | Value |
|---|---|
| rows processed | 40,000 |
| kept untouched (≤ cap) | 39,724 (99.31%) |
| turn-truncated (was > cap, salvaged) | 276 (0.69%) |
| dropped (could not fit even minimally) | **0** |
| rows written | 40,000 (**100.0% retained**) |

**Independent re-tokenization of the OUTPUT file (all 40,000 rows):**

| Check | Value |
|---|---|
| max resulting token length | **16,383** (≤ 16,384 ✅) |
| rows still over 16,384 | **0** ✅ |
| truncated rows whose final message is NOT assistant | **0** ✅ |
| **Verdict** | **ALL SAFE + final assistant targets preserved** |

Manifest sidecar (`<out>.manifest.json`) recorded: `kept_untouched=39724`,
`turn_truncated=276`, `dropped_cannot_fit=0`, `retention_pct=100.0`. (Local rows
carry no source tags, so `truncated_by_source = {untagged: 276}`; on the tagged
production blend this breaks down per subset.)

---

## Supporting evidence

**Length distribution (real template), measured separately:**

| File | p50 | p95 | max | > 8192 |
|---|---|---|---|---|
| `exp4_base_30k.jsonl` | 502 | 1015 | 4,931 | **0 (0.00%)** |
| `toolmind_10k.jsonl` | 6,039 | 13,623 | 30,574 | **2,364 (23.64%)** |

→ Overlong is **entirely a ToolMind phenomenon**; the 30k base never exceeds even
8192. At the chosen cap of 16384 (above ToolMind p95=13,623), only the extreme
tail needs trimming — hence just 276/40,000 truncated.

**Turn-truncation survival study (400 overlong ToolMind rows):**

| Cap | Salvaged (fits) | Dropped | Final target lost |
|---|---|---|---|
| 8192 | 99.5% | 0.5% | 0 |
| 12288 | 100% | 0 | 0 |
| **16384** | **100%** | **0** | **0** |

Confirms turn-aware truncation preserves the target in every case (the naive-cut
"1452 targets lost" figure does not apply once turn-truncation is used), and that
16384 salvages everything with zero drops.

---

## Production run (GB10, with the real 50k blend)

```bash
python scripts/prepare_exp4_blend.py \
  --in  data/train/processed/exp4_blend_50k.jsonl \
  --out data/train/processed/exp4_blend_16384safe.jsonl \
  --model Qwen/Qwen3-8B \
  --max-seq-length 16384
```

Then point the trainer at the `*_16384safe.jsonl` output. Acceptance gate before
training: re-tokenize the output and confirm `rows_over_16384 == 0` and
`truncated_with_nonassistant_target == 0` (the same two assertions used above).

**Status: Blocker 2 CLOSED for local data.** Re-run on the production 50k blend
once assembled; the script + acceptance gate are proven correct.
