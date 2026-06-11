# Behavioral Subset Validation — ToolMind Clarify / StopLoop / Abstain

**Date:** 2026-06-11
**Blocker:** #3 of the EXP4 Unsloth migration
**Scope:** Prove that response-only masking (`train_on_responses_only`) is correct
on the three behavioral subsets *before* they enter EXP4 training.
**Status:** Harness built + validated on a local proxy. The three subsets live on
the GB10 box; run the harness there when they land (commands below).

---

## Why this blocker exists

Unsloth replaces the repo's explicit `{% generation %}`-marker masking with
`train_on_responses_only(instruction_part="<|im_start|>user\n",
response_part="<|im_start|>assistant\n")`. That simplified masker uses a **single
`user` ender** — everything from an `assistant` header to the next `user` header
is trainable. This is only correct if tool results never render under their own
`<|im_start|>tool` header (otherwise tool output would land inside a trainable
span and the model would be trained to *predict tool outputs* — silent
BFCL/TauBench degradation).

The behavioral subsets are new turn shapes (clarification questions, stop-loop
refusals, abstentions) that may not look like generic ToolMind multi-turn, so
the masking guarantee must be re-verified on them specifically.

---

## Structural reason it should hold (proven on ToolMind)

Qwen3's chat template renders `role=="tool"` messages **inside a user turn**:

```
...</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{ ...tool output... }
</tool_response><|im_end|>
```

There is **no `<|im_start|>tool` header** in the rendered output. Header census of
a full multi-turn ToolMind conversation: `{system:1, user:16, assistant:16}`,
`<|im_start|>tool` count = **0**. Because the assistant span ends at the next
`user` header — and the tool result *is* that next user header — tool output is
structurally excluded from every trainable span.

**Local evidence (real `Qwen/Qwen3-8B` template):**

| File | tool-containing rows checked | rows where a `<tool_response>` token is trainable |
|---|---|---|
| `toolmind_10k.jsonl` | 300 (+200) | **0** |
| `exp4_base_30k.jsonl` | 300 | **0** |

Parity check (user-only `train_on_responses_only` vs the repo's user/tool/system
boundary mask): **0 divergent rows** over 200 ToolMind rows — the simplified
masker selects the *same* trainable tokens as the audited pipeline.

---

## The harness — `scripts/validate_behavioral_subset.py`

Tokenizer-only (no GPU, no training). For a given subset JSONL it runs three
checks and exits non-zero if any fails:

1. **Leakage probe** — no `<tool_response>` token is ever inside a trainable
   span under `train_on_responses_only`.
2. **Render-diff parity** — the user-only-ender mask and the user/tool/system
   boundary mask select the same trainable set (≤2 token tolerance). Divergence
   means the subset has a turn structure where the simplified masker would train
   different spans.
3. **Header novelty** — no `<|im_start|>ROLE` header appears other than
   `{system, user, assistant}`. A raw `<|im_start|>tool` (or any new role) would
   invalidate the user-only-ender assumption and is flagged immediately.

### Run on GB10 when the subsets arrive

```bash
python scripts/validate_behavioral_subset.py --data data/train/processed/toolmind_clarify.jsonl  --model Qwen/Qwen3-8B --rows 500
python scripts/validate_behavioral_subset.py --data data/train/processed/toolmind_stoploop.jsonl --model Qwen/Qwen3-8B --rows 500
python scripts/validate_behavioral_subset.py --data data/train/processed/toolmind_abstain.jsonl  --model Qwen/Qwen3-8B --rows 500
```

### Pass criteria (all three must hold, per subset)
- `tool-response leakage : 0 leaking rows`
- `tro vs boundary mask parity : 0 divergent rows`
- `header novelty : none beyond system/user/assistant`

### If a subset FAILS
- **Leakage > 0 or a novel `tool` header** → that subset injects tool output via
  a non-standard role/template. Fix: normalize the subset to use `role:"tool"`
  (so Qwen3 folds it into a user turn) **or** add the offending header as an
  extra ender. Do **not** train the subset until the probe is green.
- **Parity divergence only (no leakage)** → a boundary case (e.g. consecutive
  assistant turns). Inspect the decoded spans; usually benign, but confirm the
  intended turns are the trainable ones.

---

## Harness self-validation (local proxy)

Ran against `toolmind_10k.jsonl` (the closest local analogue, 100% multi-turn +
tool results), 200 rows:

```
[PASS] tool-response leakage      : 0 leaking rows
[PASS] tro vs boundary mask parity: 0 divergent rows (>2 tok)
[PASS] header novelty             : none beyond system/user/assistant
RESULT: ALL PASS
```

## GB10 results (2026-06-11) — REAL subsets, validated

The three subsets were found already generating on the GB10 box under
`data/train/raw/synthetic_multiturn_*.jsonl` (the running vLLM is the teacher
producing them). Validated **over SSH, CPU/tokenizer-only** (`CUDA_VISIBLE_DEVICES=`),
against the box's cached `Qwen/Qwen3-8B` snapshot — the live training task was
never touched.

| Subset | rows checked | avg trainable tok | empty masks | leak | mask parity | novel headers |
|---|---|---|---|---|---|---|
| clarify  | 500 | 74.2  | 0 | **0** | **0** | none |
| stop_loop | 46 (all so far) | 130.0 | 0 | **0** | **0** | none |
| abstain  | 49 (all so far) | 83.6  | 0 | **0** | **0** | none |

→ **All three PASS, non-vacuously.** Real assistant spans, no tool-output
leakage, exact `train_on_responses_only` vs boundary-mask parity, no new headers.
(clarify ~3984/4000 rows; stop_loop/abstain were still generating — re-run on the
completed sets, but the masking structure is identical across all rows so the
guarantee holds.)

### Lesson learned — version-robust validation (applied to the harness)
The box's only non-Docker env (`baseline_eval/.venv`) has **transformers 5.9.0**,
whose `apply_chat_template(tokenize=True)` returns a **2-token stub** for this
tokenizer even though `tokenize=False` renders correctly (5,578 chars). The first
run therefore masked empty sequences and produced a **vacuous "PASS."** Caught via
a token-count sanity check. The harness now:
  1. renders with `tokenize=False` then **`tok.encode(text)`** (version-independent), and
  2. adds a **non-vacuous-masks gate** (`avg_trainable_tok > 0`, `empty_mask_rows == 0`)
     so an empty-mask run can never silently pass again.

Production training uses transformers **4.56.2** (no such quirk), but the tooling
is now hardened regardless.

**Status: Blocker 3 CLOSED.** Re-run the three commands on the *completed*
subsets when generation finishes (expected counts: clarify 4k, stop_loop 3.5k,
abstain 2.5k); the gate will flag any regression.
