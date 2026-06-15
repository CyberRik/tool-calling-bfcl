# Synthetic Data Generation

Active-learning pipeline that uses a 72B teacher model to generate targeted
training examples, closing the gaps that the base ToolACE + xLAM + ToolMind
dataset leaves behind.

---

## Why synthetic data

The base training set (`train_with_toolmind_10k.jsonl`) covers breadth well
but has two structural gaps:

| Gap | Effect on student |
|-----|-------------------|
| Nearly all examples show a *correct first attempt* | Model never learns to recover from tool errors at inference time |
| No examples where the right answer is *not* calling a tool | Model over-triggers, calling tools for out-of-domain queries |

Synthetic data patches both gaps with examples generated from real tool
schemas that already exist in the training distribution, so nothing is
artificially out-of-domain.

---

## What is generated

> **2026-06-15 — Recovery generators added (EXP6).** The EXP5 audit
> (`docs/EXP5_MULTITURN_AUDIT.md`) showed the shipped modes
> (`clarify`/`stop_loop`/`abstain`) never taught autonomous tool-error
> *recovery* — and `stop_loop` teaches the opposite (give up after two tries).
> Two recovery generators now fill that gap (see §"Recovery generators" below):
> a teacher-driven `recovery` mode and an executor-grounded `recovery_multistep`
> script.

### 1. Multi-turn self-correction (`synthetic_multiturn.jsonl`)

Each example shows the full error-recovery loop:

```
user request
  → assistant calls tool with subtly wrong args
  → tool returns an error
  → assistant self-corrects and retries
  → tool returns success
  → assistant outputs []
```

This teaches the model to:
- Diagnose error messages from tool results
- Emit a corrected call without user intervention
- Recognise when a task is complete (`[]` signal)

### 2. Negative / refusal examples (`synthetic_negatives.jsonl`)

Each example shows an out-of-domain query answered in plain text, with
real tools visible in context. This teaches the model:
- When **not** to call any tool
- How to answer from general knowledge while ignoring irrelevant tools
- Precision (avoiding spurious tool calls)

---

## Architecture

```
synthetic_data_gen/
├── tool_sampler.py                  ← shared: samples real tools from processed data
├── generate_synthetic_multiturn.py  ← generates self-correction examples
├── generate_synthetic_negatives_72b.py  ← generates refusal/no-call examples
└── test_teacher.py                  ← smoke test: verifies teacher model loads

scripts/
└── build_synthetic_blend.py         ← merges synthetic + base → new training file

data/
└── train/
    ├── raw/                         ← generation scripts append here
    │   ├── synthetic_multiturn.jsonl
    │   └── synthetic_negatives.jsonl
    └── processed/                   ← blend script writes here
        ├── train_with_toolmind_10k.jsonl  (current base)
        └── train_with_synthetic_v1.jsonl  (after blending)
```

### Tool sampling — why it matters

Both generation scripts call `tool_sampler.load_tool_pool()` which reads the
current processed training file and builds a deduplicated pool of real tool
schemas. Each generation prompt receives a random sample of 3–4 tools from
this pool.

This is critical: **no hardcoded tools**. The generated examples reference
the same tool vocabulary the student model already trains on, so the signal
transfers directly. The previous version used GorillaFileSystem and TwitterAPI
which are never evaluated and provided zero transfer benefit.

---

## Data format

### What the generation scripts write (`data/train/raw/`)

OpenAI-chat format, one JSON object per line:

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "calculate_calorie_intake",
        "description": "Calculates daily calorie needs ...",
        "parameters": {
          "type": "object",
          "properties": {
            "weight_kg": {"type": "number", "description": "Body weight in kg"},
            "age":       {"type": "integer", "description": "Age in years"}
          },
          "required": ["weight_kg", "age"]
        }
      }
    }
  ],
  "messages": [
    {"role": "user", "content": "How many calories should I eat? I'm 70 kg and 30 years old."},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "calculate_calorie_intake", "arguments": "{\"weight_kg\": 70, \"age\": \"30\"}"}}]},
    {"role": "tool",      "content": "Error: age must be an integer, not a string.", "tool_call_id": "call_0"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "calculate_calorie_intake", "arguments": "{\"weight_kg\": 70, \"age\": 30}"}}]},
    {"role": "tool",      "content": "{\"calories\": 2100, \"protein_g\": 140}", "tool_call_id": "call_1"},
    {"role": "assistant", "content": "[]"}
  ]
}
```

Key invariants enforced by the generation scripts before writing:

- `tools` is a non-empty list of `{"type": "function", "function": {...}}` objects
- `arguments` is always a **JSON-encoded string** (not a dict)
- Every `tool` message has `tool_call_id` matching the preceding assistant call
- Tool names in calls exactly match names in the `tools` list
- Negative examples contain **no** `tool_calls` in any message

### What the preprocessor produces (`data/train/processed/`)

`build_synthetic_blend.py` runs the raw files through the standard
`_normalize_row → validate_example` pipeline. Two transformations happen:

1. **BFCL conversion**: `tool_calls` structs on assistant messages are
   converted to the native Python-AST string format the model outputs at
   inference (e.g., `[calculate_calorie_intake(weight_kg=70, age=30)]`).
2. **Completion injection**: if a `tool` message is not followed by an
   assistant turn, a `[]` assistant message is automatically appended.

After preprocessing, every row matches the unified `Example` Pydantic schema
and is indistinguishable from ToolACE / xLAM / ToolMind rows — the trainer
sees a single homogeneous file.

---

## Step-by-step: full pipeline

All commands run from the **repo root** using the project venv.

### Step 0 — Prerequisites

```bash
# Teacher model must be present
ls /home/team-a/Desktop/qwen2.5-72b-instruct-awq

# Base processed dataset must exist
ls data/train/processed/train_with_toolmind_10k.jsonl

# Output dir exists (created during setup, tracked with .gitkeep)
ls data/train/raw/
```

### Step 1 — Smoke-test the teacher model

Verifies the 72B model loads and produces output before committing to a full
generation run.

```bash
.venv/bin/python synthetic_data_gen/test_teacher.py
```

Expected output: model loads in ~100 s, prints a sample generation, exits 0.

### Step 2 — Generate multi-turn self-correction examples

```bash
.venv/bin/python synthetic_data_gen/generate_synthetic_multiturn.py \
    --num-examples 200 \
    --tools-per-example 4 \
    --processed-data data/train/processed/train_with_toolmind_10k.jsonl \
    --output data/train/raw/synthetic_multiturn.jsonl \
    --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq \
    --gpu-memory-utilization 0.85 \
    --seed 42
```

| Flag | Default | Notes |
|------|---------|-------|
| `--num-examples` | 50 | Total examples to generate in this run |
| `--tools-per-example` | 4 | Tools shown to teacher per prompt (3–5 is the sweet spot) |
| `--processed-data` | `train_with_toolmind_10k.jsonl` | Source for real tool schemas |
| `--output` | `data/train/raw/synthetic_multiturn.jsonl` | **Appended to** — safe to run multiple times |
| `--gpu-memory-utilization` | 0.85 | Lower this if running alongside training |
| `--seed` | 42 | Controls which tools are sampled per prompt |

The script prints a rejection breakdown at the end. A 10–20 % rejection rate
is normal (LLM occasionally wraps output in markdown or uses a wrong tool name).
Above 40 % — check the teacher model or reduce `--tools-per-example`.

### Step 3 — Generate negative / refusal examples

```bash
.venv/bin/python synthetic_data_gen/generate_synthetic_negatives_72b.py \
    --num-examples 100 \
    --tools-per-example 3 \
    --processed-data data/train/processed/train_with_toolmind_10k.jsonl \
    --output data/train/raw/synthetic_negatives.jsonl \
    --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq \
    --gpu-memory-utilization 0.85 \
    --seed 42
```

Same flags as above. Negatives are simpler for the teacher to get right —
expect a lower rejection rate (~5 %).

### Step 4 — Check raw output (optional sanity check)

```bash
# Count lines written
wc -l data/train/raw/synthetic_multiturn.jsonl
wc -l data/train/raw/synthetic_negatives.jsonl

# Spot-check a sample
head -1 data/train/raw/synthetic_multiturn.jsonl | python3 -c "import json,sys; d=json.load(sys.stdin); [print(m['role'],':',str(m)[:120]) for m in d['messages']]"
```

### Step 5 — Build the blended training file

```bash
.venv/bin/python scripts/build_synthetic_blend.py \
    --base data/train/processed/train_with_toolmind_10k.jsonl \
    --raw-dir data/train/raw \
    --output data/train/processed/train_with_synthetic_v1.jsonl \
    --seed 42
```

This script:
1. Runs all `*.jsonl` files in `--raw-dir` through `_normalize_row → validate_example`
2. Prints a preprocessing summary (rows kept / rejected / rejection reasons)
3. Concatenates with the base dataset
4. Shuffles deterministically
5. Writes the blend and prints the config line to paste

Expected terminal output:

```
Preprocessing synthetic raw files from data/train/raw …
  files processed  : 2
  rows in          : 300
  kept             : 261
  rejected         : 39

Loading base dataset: data/train/processed/train_with_toolmind_10k.jsonl …
  base rows        : 50457
  synthetic rows   : 261

Writing 50718 rows to data/train/processed/train_with_synthetic_v1.jsonl …
Done. Wrote 50718 rows.

Next step — update your training config:
  data:
    train_file: data/train/processed/train_with_synthetic_v1.jsonl
```

### Step 6 — Wire the new dataset into training

Open `configs/train_toolmind.yaml` (or create a new config for the next
experiment) and update the `data` block:

```yaml
data:
  train_file: "data/train/processed/train_with_synthetic_v1.jsonl"
  schema_dropout_prob: 0.15
```

### Step 7 — Resume training from the latest checkpoint

```bash
.venv/bin/python scripts/train.py \
    --config configs/train_toolmind.yaml \
    --resume auto
```

`--resume auto` picks up the highest-numbered checkpoint in
`outputs/checkpoints/toolmind_10k_blend_exp3/` automatically.

---

## Running subsequent rounds (iterative improvement)

The generation scripts **append** to the output files rather than overwriting.
To add more examples in a later round:

```bash
# Round 2 — generate another 200 multi-turn examples with a different seed
.venv/bin/python synthetic_data_gen/generate_synthetic_multiturn.py \
    --num-examples 200 \
    --seed 100 \
    --output data/train/raw/synthetic_multiturn.jsonl   # same file, appended

# Rebuild the blend
.venv/bin/python scripts/build_synthetic_blend.py \
    --base data/train/processed/train_with_toolmind_10k.jsonl \
    --output data/train/processed/train_with_synthetic_v2.jsonl
```

Then update `train_file` in the config to `train_with_synthetic_v2.jsonl` and
resume from the latest checkpoint.

---

## Running with reduced GPU utilization

If training is running in parallel and you need to share the GPU:

```bash
# Start CUDA MPS daemon (one-time per boot)
export CUDA_VISIBLE_DEVICES=0
nvidia-cuda-mps-control -d
echo "set_default_active_thread_percentage 50" | nvidia-cuda-mps-control

# Run generation at lower utilization
.venv/bin/python synthetic_data_gen/generate_synthetic_multiturn.py \
    --gpu-memory-utilization 0.40 \
    ...

# When done
echo quit | nvidia-cuda-mps-control
```

---

## Failure modes and remedies

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Rejection rate > 40 % on multiturn | Teacher wraps output in markdown or uses wrong tool name | Verify `test_teacher.py` first; lower `--tools-per-example` to 2–3 |
| `json_parse_failed` dominates rejections | LLM output is not valid JSON | Check teacher model is loading correctly; ensure AWQ quant is matching the model |
| `unknown tool name` rejections | Teacher hallucinated a tool not in the sample | Normal at low rates; reduce `--tools-per-example` if it exceeds 20 % |
| `build_synthetic_blend.py` exits with "no synthetic examples passed validation" | Raw files are empty or all-invalid | Inspect `data/train/raw/*.jsonl` manually; re-run generation |
| OOM when running alongside training | `--gpu-memory-utilization` too high | Set to 0.40 or lower; or wait until training finishes |
| Training loss spikes after blending | Synthetic examples are too hard / data is imbalanced | Reduce synthetic count (keep it under 5 % of base size initially) |

---

## Recovery generators (EXP6 — the autonomous error-recovery fix)

Goal: teach the model to read a raw tool error, issue **only the next corrective
action** (never re-emit the batch, never narrate, never ask the user), and stop
with `[]` once the goal state is reached. Two complementary sub-modes:

### A1 — teacher-driven `recovery` (stateless, broad coverage)
A 4th mode in `generate_synthetic_multiturn.py`. Same proven recipe as the other
modes (spec pre-selection → skeleton-last prompt → structured-JSON decoding →
deterministic `_validate` → optional `--judge`). Arc: user → call with a
subtly-wrong arg → raw error → **self-corrected call (no user turn)** → success →
`[]`. The validator enforces: acts first (no narration before the first call),
≥2 differing calls, an error precedes recovery, the final tool result is a
success, ends with `[]`.

```bash
source /home/team-a/Desktop/ToolCallLM_finetune/.venv/bin/activate
export PATH=/usr/local/cuda/bin:$PATH HF_HUB_OFFLINE=1
python synthetic_data_gen/generate_synthetic_multiturn.py \
    --mode recovery --num-examples 100 --enforce-eager --judge \
    --gpu-memory-utilization 0.80 \
    --dump-rejects runtime/recovery_rejects.jsonl
# NOTE: use 0.80, NOT the script default 0.90 — only ~99 GB of the 119.6 GB
# unified pool is free with the desktop running; 0.90 fails vLLM engine init.
```

### A2 — executor-grounded `recovery_multistep` (stateful, highest fidelity)
`synthetic_data_gen/generate_recovery_multistep.py`. Imports the REAL BFCL
backend (`bfcl_eval ... GorillaFileSystem`), seeds NOVEL file-tree scenarios (our
own — NOT the BFCL test cases) and **executes** each call so tool results are
authentic (`{"error": ...}` / success). Five arc families (cat/echo/rm/rmdir/mv)
covering cd/ls/find navigation. Every emitted arc is verified: first attempt
errors, final attempt succeeds, no succeeded call is ever re-issued.
**CPU-only — safe to run with the GPU busy.**

```bash
python synthetic_data_gen/generate_recovery_multistep.py \
    --num-examples 2000 --seed 42 \
    --output data/train/raw/synthetic_recovery_multistep.jsonl
```

Both write the standard raw schema (`{"messages":[...], "tools":[...]}`) and flow
through `build_synthetic_blend.py` unchanged — `preprocess_directory` converts the
structured `tool_calls` into the XLAM training string `[func(arg='v')]` while
tool results stay as raw `{"error": ...}` strings (matching BFCL feedback).

---

## File reference

| File | Purpose |
|------|---------|
| `synthetic_data_gen/tool_sampler.py` | Load real tool specs from processed data; sample N tools randomly |
| `synthetic_data_gen/generate_synthetic_multiturn.py` | Multi-turn examples; modes: clarify / stop_loop / abstain / **recovery** |
| `synthetic_data_gen/generate_recovery_multistep.py` | **Executor-grounded** stateful error-recovery (real GorillaFileSystem) |
| `synthetic_data_gen/generate_synthetic_negatives_72b.py` | Generate no-call / refusal examples |
| `synthetic_data_gen/test_teacher.py` | Smoke test for the teacher model |
| `scripts/build_synthetic_blend.py` | Preprocess raw synthetic + merge with base → new training file |
| `data/train/raw/` | Landing zone for raw generation output |
| `data/train/processed/train_with_synthetic_v*.jsonl` | Blended training files (gitignored if large) |
| `src/toolcall_lm/data/preprocess.py` | Normalization + Pydantic validation used by the blend script |
| `src/toolcall_lm/data/schema.py` | Pydantic schema every training row must satisfy |
