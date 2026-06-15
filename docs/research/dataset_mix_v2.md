# Dataset Mix v2 — What ToolMind Teaches, What to Cut, What to Add

**Date:** 2026-06-15 **Status:** proposal (immediate prune is ready to run)
**Evidence:** `scripts/analyze_toolmind_behavior.py`, `scripts/bucket_toolmind.py`,
`scripts/analyze_seqlen_value.py`, `scripts/audit_toolmind_local.py`,
`scripts/select_toolmind_recovery.py` **Related:** `seqlen_value_audit.md`,
`EXP5_MULTITURN_AUDIT.md`, `synthetic_behavioral_audit.md`

---

## 0. UPDATE 2026-06-15 — rebuild from the full 163k supersedes the 10k prune

The 10k was **selected** (not shortened) from the full `Nanbeige/ToolMind`
`graph_syn_datasets` split (**163,180 rows**) by a composite score
(`integrate_toolmind.py:120-138`) that weighted **length/dependency-depth** and gave
**no penalty** for the failure modes — so it concentrated gold *and* poison together.

Full-set bucketing (`scripts/audit_toolmind_local.py`, all 163k):

| bucket | full 163k | rate | our old 10k |
|---|---|---|---|
| keep_gold (error→recovered) | **14,245** | 8.7% | 2,216 |
| keep_deep (no error) | 23,296 | 14.3% | 4,425 |
| keep_shallow | 68,966 | 42.3% | 885 |
| cut_loopy | 4,440 | 2.7% | 1,444 |
| cut_giveup | 6,002 | 3.7% | 1,030 |
| cut_trivial+chatter | 46,231 | 28.3% | — |

**We trained on only 2,216 / 14,245 = 15.6% of the available recovery gold.** Gold is
also *shorter* than what the old score picked (gold sample: mean **4,366 tok, 91.7%
≤8192**, vs old-10k mean 6,807). So a recovery-first re-selection improves signal **and**
reduces length. → **Do not prune the 10k (§2); rebuild from 163k:**
`scripts/select_toolmind_recovery.py --n 15000` → `toolmind_recovery_15k.jsonl`
(14,245 gold + 755 deep, 0 poison, verified). The §2 prune below is retained only as the
record of how the poison buckets were defined.

## 1. The empirical picture of the current blend (50,893 rows)

| source | rows | role it actually plays (measured) |
|---|---|---|
| base / xLAM | 30,000 | short (p50≈500, max 4,931), single- & light-multi-turn breadth, AST coverage. Healthy. |
| **ToolMind** | 10,000 | **deep** multi-turn (100% multi-turn, tool-calls p50=6/mean 7.5/max 247), 99.8% JSON-dict results, 100% `<think>`. **Teaches error-recovery: after a tool error, re-calls a corrected tool 72% of the time.** This is the target multi-turn skill — but ~25% of it is poison (below). |
| clarify | 3,984 | short (max 1,894), teaches ask-then-call and `[]` termination. Useful but over-weighted toward termination. |
| abstain | 2,925 | short, teaches refuse/`[]`. Same termination-bias risk. |
| stoploop (repaired) | 3,984 | short, loop-suppression counterweight. |

**Key correction to prior notes:** ToolMind is *not* shallow verbosity. It is the only
source that teaches deep stateful recovery — the exact gap `EXP5_MULTITURN_AUDIT`
identified. The audit's "narrate/give-up" observation was the *model's eval behavior*,
driven (we now believe) substantially by the poison subset in §2 plus the
over-representation of `[]`-termination from clarify+abstain.

## 2. Cut: the 24.7% of ToolMind that deteriorates the model

`scripts/bucket_toolmind.py` (priority-ordered classification):

| bucket | rows | keep? | why |
|---|---|---|---|
| deep multi-call, no error | 4,425 (44.2%) | KEEP | core multi-turn competence |
| error-RECOVERY (gold) | 2,216 (22.2%) | KEEP | teaches the missing skill |
| shallow multi-turn (2–3 calls) | 885 (8.8%) | KEEP | fine |
| **degenerate / loopy** (calls>30 or ≥3 identical repeats; max 247) | **1,444 (14.4%)** | **CUT** | teaches the repetition loop `stoploop` fights; also the longest, costliest rows |
| **error never recovered (give-up)** | **1,030 (10.3%)** | **CUT** | teaches narrate-on-error / give-up — the eval failure mode |

→ **Prune ToolMind 10,000 → 7,526.** Removes the two failure-mode teachers and trims the
expensive long tail. Ready-to-run: `scripts/filter_toolmind.py` (writes
`data/train/processed/toolmind_7k5.jsonl` + a manifest of what was dropped).

> The cut criteria are deliberately conservative/structural. Before committing, spot-read
> ~30 dropped rows from each CUT bucket (`scripts/_peek_toolmind.py`) to confirm we are not
> discarding legitimate long-but-correct chains. Tune `calls>30` / `dup_run>=3` if needed.

## 3. Rebalance termination-biased synthetic data

`EXP5_MULTITURN_AUDIT` shows the model over-emits `[]` / gives up mid-trajectory.
clarify (3,984) + abstain (2,925) = 6,909 rows whose *target* is frequently `[]` or a
clarifying question — they are correct in isolation but, at ~14% of the blend, push the
prior toward early termination. **Down-weight, don't delete** (the behaviors are real):

- clarify 3,984 → ~2,000
- abstain 2,925 → ~1,500
- stoploop 3,984 → ~2,000 (keep enough to counter the loopy pattern we just cut from ToolMind)

## 4. Add: recovery-dense data (the part 8192 actually earns)

The long-context budget compounds only if filled with deep, *stateful* recovery, not more
verbosity. Two cheap sources, in order of effort:

1. **Up-weight ToolMind's own gold.** Duplicate/oversample the 2,216 error-recovery rows
   (e.g. 2×) so recovery is a larger fraction of multi-turn signal without new synthesis.
2. **Synthesize Stage-A recovery trajectories** per `EXP5_MULTITURN_AUDIT`: realistic tool
   errors (bad param, missing field, transient failure) → corrected re-call → success,
   with **raw-dict tool results matching ToolMind's shape** (consistency matters — see §5).
   Target 3,000–5,000.

## 5. FINAL v2 blend (recommended)

| source | v1 | **v2** | file | rationale |
|---|---|---|---|---|
| base xLAM | 30,000 | **30,000** | `exp4_base_30k.jsonl` | single-turn AST + breadth; short (~20% of tokens), cheap to keep |
| ToolMind recovery-dense | 10,000 | **15,000** | `toolmind_recovery_15k.jsonl` | 14,245 gold + 755 deep, **0 poison**; 6.4× the recovery signal; mean 4,366 tok |
| clarify | 3,984 | **2,000** | `synthetic_multiturn_clarify.jsonl` | KEEP, down-weight: distinct "ask for missing arg" skill, but de-bias `[]` |
| abstain | 2,925 | **1,500** | `synthetic_multiturn_abstain.jsonl` | KEEP, down-weight: distinct irrelevance/refusal skill, de-bias `[]` |
| stoploop (repaired) | 3,984 | **0 (DROP)** | — | purpose (suppress loops) now served by *excluding* the 4,440 loopy ToolMind rows; was the weakest/most-fragile synthetic — keeping it risks re-teaching the pattern |
| **total** | 50,893 | **~48,500** | | ~6% fewer tokens than v1, 6.4× recovery gold, zero poison |

Token budget ≈ 89M (v1 ≈ 95M): base 30k×~650 + ToolMind 15k×~4,366 + clarify 2k×~970 +
abstain 1.5k×~980. Keep `max_seq_length=8192` (91.7% of gold fits; turn-aware pre-pass
handles the 8.3% tail) and `group_by_length=true`.

> **stoploop note:** if you want loop-suppression insurance, keep ~1,000 of the *repaired*
> variant as an ablation arm — but the cleaner experiment drops it, since v2 no longer
> *injects* loops anywhere.

**Format consistency to enforce when building (`prepare_exp5_blend.py` pre-pass):** all
sources already share the OpenAI `tool_calls` schema, but tool-*result* shape differs
(ToolMind JSON-dict / xLAM array-wrapped / synth NL-prose). Standardize tool results to a
single JSON-dict convention so the recovery skill transfers cleanly; this is the leading
non-poison suspect for why v1 multi-turn didn't move.

## 6. Validation (cheap-first, per the multi-turn audit)

1. Prune ToolMind → rebuild blend → re-run `analyze_seqlen_value.py` to record the real
   token/time reduction.
2. **A/B at a few hundred steps**, eval **multi-turn only**: v1 blend vs v2 (pruned +
   rebalanced). Watch `multi_turn_base` and `multi_turn_long_context` (v1 floor 0.150) and
   the recovery-after-error rate. If pruning alone lifts recovery, the poison-cancellation
   hypothesis (§1) is confirmed.
3. Only then spend on Stage-A synthesis (§4.2).

## 7. Immediate next action

```
python scripts/filter_toolmind.py \
  --in  data/train/processed/toolmind_10k.jsonl \
  --out data/train/processed/toolmind_7k5.jsonl
# then rebuild the 8192-safe blend with the pruned ToolMind + rebalanced synth,
# re-run prepare_exp5_blend.py, point train_file at the new blend.
```
Keep `max_seq_length=8192` and `group_by_length=true` (see `seqlen_value_audit.md`).
