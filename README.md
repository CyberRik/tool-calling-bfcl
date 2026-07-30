# ToolCallLM

End-to-end tool-calling LLM project for an NVIDIA DGX Spark.

You can: take an open base model (default **Qwen3-8B**), fine-tune it with
LoRA/QLoRA on a tool-calling dataset, evaluate it on **BFCL**, run inference
through a CLI, and serve it via a FastAPI app. Everything is driven by YAML
configs and small, readable Python modules.

> If you've never run a fine-tune before: jump to [Minimal reproducible run](#minimal-reproducible-run).
> It completes in under 30 minutes.

---

## Attribution

This project was built by a two-person team during an internship at
Otsuka Corporation (Tokyo), May–July 2026:

- **[Abhay Chandra](https://github.com/abhaychandra123)** — ~87 commits
- **[Ritankar Mondal](https://github.com/CyberRik)** — ~104 commits

It was close to an even split, and most of the repository was touched by both
of us. Where ownership was clearer:

| Area | Primarily |
|---|---|
| `src/toolcall_lm/training/` — training loop, QLoRA/FP8 paths, throughput work | Ritankar |
| `src/toolcall_lm/data/` — preprocessing, blending, loss masking, ToolACE splits | Ritankar |
| `tests/` | Ritankar |
| `src/toolcall_lm/api/`, `src/toolcall_lm/inference/` — serving and inference | Abhay |
| `src/toolcall_lm/eval/` — BFCL runner and failure analysis | Shared; the vLLM-backed BFCL runner was written by Abhay |
| `configs/`, `scripts/` | Shared, roughly evenly |

`git log` and `git shortlog -sne` are the authoritative record — please use those
rather than this table if you need precision. This mirror lives under
[@CyberRik](https://github.com/CyberRik) so that Ritankar can point to his own
work; the upstream team repository is
[abhaychandra123/ToolCallLM](https://github.com/abhaychandra123/ToolCallLM).

No Otsuka customer data, credentials, or production configuration is included in
this repository — only code and the public datasets it consumes.

---

## Table of contents

1. [What you get](#what-you-get)
2. [Repository layout](#repository-layout)
3. [STEP 1 — Environment setup](#step-1--environment-setup)
4. [STEP 2 — Install dependencies](#step-2--install-dependencies)
5. [STEP 3 — Configure paths](#step-3--configure-paths)
6. [STEP 4 — Download datasets](#step-4--download-datasets)
7. [STEP 5 — Preprocess training data](#step-5--preprocess-training-data)
8. [STEP 6 — Inspect processed data](#step-6--inspect-processed-data)
9. [STEP 7 — Dry-run training](#step-7--dry-run-training)
10. [STEP 8 — Full training](#step-8--full-training)
11. [STEP 9 — Inference test](#step-9--inference-test)
12. [STEP 10 — BFCL evaluation](#step-10--bfcl-evaluation)
13. [STEP 11 — Launch API server](#step-11--launch-api-server)
14. [How to know the pipeline is working](#how-to-know-the-pipeline-is-working)
15. [Minimal reproducible run](#minimal-reproducible-run)
16. [The four "named" workflows](#the-four-named-workflows)
17. [Architecture overview](#architecture-overview)
18. [Extending this project](#extending-this-project)
19. [Common failure modes](#common-failure-modes)
20. [Scaling up after baseline works](#scaling-up-after-baseline-works)

---

## What you get

- A clean, commented Python package under `src/toolcall_lm/`.
- A YAML config system with `extends:` inheritance.
- Preprocessing for 3 common dataset shapes (OpenAI / ShareGPT / Alpaca).
- A schema-validated training pipeline (SFT + LoRA via TRL/PEFT).
- An inference engine usable from CLI or FastAPI.
- A BFCL runner with custom failure analysis.
- Unit tests including an end-to-end dry run.
- A README that tells you exactly what to type at every step.

---

## Repository layout

```
configs/        YAML configs (base + 5 concrete recipes)
src/toolcall_lm/
  utils/        seeding, config loader, logging, IO, checkpoint helpers
  data/         schema, preprocess, dataset builder, inspector
  prompt/       chat template + tool-spec rendering
  validators/   parse + validate model JSON outputs
  training/     SFTTrainer + LoRA/QLoRA wiring
  inference/    InferenceEngine + CLI driver
  api/          FastAPI server (chat + tool-call + health)
  eval/         BFCL runner + failure analysis + run comparison
  tracking/     W&B helpers
scripts/        thin CLI wrappers
tests/          pytest sanity checks
data/           (gitignored) datasets go here
outputs/        (gitignored) checkpoints, logs, eval results
docs/           architecture, data format, troubleshooting
```

---

## STEP 1 — Environment setup

### Prerequisites

- **Hardware:** NVIDIA DGX Spark (or any Linux host with an NVIDIA GPU).
- **Python:** 3.11 or newer.
- **CUDA:** 12.4+ driver. DGX OS ships this.
- **Disk:** ~80 GB free.
- **Tools:** `git`, `make`, `bash`.

### Create a virtual environment

```bash
cd ~                          # or wherever you keep code
git clone <your-fork> ToolCallLM   # or use this directory directly
cd ToolCallLM
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

**What success looks like:** `python --version` prints 3.11.x, `which python`
points inside `.venv/`.

---

## STEP 2 — Install dependencies

### Install PyTorch (DGX Spark ARM CUDA wheels)

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch torchvision torchaudio
```

### Install the rest

```bash
pip install -r requirements.txt
pip install -e .              # install our package in editable mode
```

### Verify the environment

```bash
python scripts/verify_env.py
```

**Expected output:** a table where every required component shows `OK`.
GPU section should print your GPU name and memory. If `bitsandbytes` shows
`MISSING`, you can still proceed — see [Common failure modes](#common-failure-modes).

**Common failures:**
- *`torch.cuda.is_available() == False`* — wrong torch wheel (you got the
  CPU build by accident). Reinstall using the explicit index URL above.
- *`flash_attn` missing* — fine, we fall back to SDPA.

---

## STEP 3 — Configure paths

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

```bash
DATA_DIR=./data
OUTPUT_DIR=./outputs
HF_HOME=./.hf_cache
BASE_MODEL=Qwen/Qwen3-8B
```

If you have a HF token (for gated models), put it in `HUGGINGFACE_TOKEN`.
If you want W&B tracking, fill in `WANDB_API_KEY`.

**Verify:** open `configs/base.yaml`. The `paths:` block should reference
`./data` and `./outputs`; that matches what's in `.env`.

---

## STEP 4 — Download datasets

### 4a) BFCL data

```bash
bash scripts/download_bfcl.sh
```

This sparse-clones the Berkeley function-calling-leaderboard data into
`./data/bfcl/berkeley-function-call-leaderboard/data/`.

**Expected output:** at the end, `==> Success. <N> BFCL JSON files`.
Typical N is several hundred.

**Verify:**
```bash
ls data/bfcl/berkeley-function-call-leaderboard/data | head
```
You should see files like `BFCL_v3_simple.json`, `BFCL_v3_parallel.json`, etc.

### 4b) Your training data

Drop one or more `.jsonl` files into `./data/train/raw/`. Accepted shapes
are documented in `docs/DATA_FORMAT.md`. The simplest valid example file:

```bash
mkdir -p data/train/raw
cat > data/train/raw/toy.jsonl <<'EOF'
{"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"What's the weather in Mumbai?"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Mumbai\"}"}}]}]}
EOF
```

**For real runs:** point this directory at a tool-calling dataset like
[ToolBench](https://github.com/OpenBMB/ToolBench), [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k),
or a synthetic dataset you generated yourself.

---

## STEP 5 — Preprocess training data

```bash
  python scripts/preprocess_data.py --config configs/base.yaml
```

**Expected output:** a summary like:

```
=== Preprocess summary ===
  input files     : 1
  total rows in   : 1
  kept            : 1
  rejected        : 0
```

If `rejected > 0`, the script prints why. Fix your raw data or extend
`_normalize_row` in `src/toolcall_lm/data/preprocess.py`.

**Expected on-disk output:**
```
data/train/processed/train.jsonl
```

---

## STEP 6 — Inspect processed data

```bash
python scripts/inspect_data.py --config configs/base.yaml --n 3
```

**Expected output:** 3 pretty-printed example panels followed by a
validation summary. `Schema FAILED` should be `0`. If anything fails here,
DO NOT proceed to training.

---

## STEP 7 — Dry-run training

```bash
python scripts/train.py --config configs/train_dry_run.yaml
```

This trains for 10 steps on 64 examples. Total wall time: 2-5 minutes on a
DGX Spark with Qwen3-8B.

**Expected output:**
```
step=1   loss=2.34  lr=2.00e-04
step=2   loss=2.20  lr=2.00e-04
...
step=10  loss=1.42  lr=2.00e-04
```

**What success looks like:** loss decreases (it doesn't have to fall a lot
— a smooth downward trend over 10 steps is enough). If loss is flat or
NaN, see [Common failure modes](#common-failure-modes).

**Expected on-disk output:**
```
outputs/checkpoints/dry_run/final/
   adapter_config.json
   adapter_model.safetensors
   tokenizer files...
   resolved_config.json
   training.log
```

---

## STEP 8 — Full training

```bash
python scripts/train.py --config configs/train_lora_bf16.yaml
```

For a 1k-example tool-calling dataset, 3 epochs at the default settings
takes ~30-60 minutes. The trainer writes checkpoints every 200 steps under
`outputs/checkpoints/lora_bf16_baseline/checkpoint-NNN/` and the final
adapter under `.../final/`.

**Expected output:**
```
step=10   loss=2.10  lr=...
...
step=100  eval_loss=1.85
step=200  eval_loss=1.60   <- check that eval loss tracks train loss down
...
```

**What success looks like:**
- train loss decreasing steadily
- eval loss decreasing (and not exploding)
- final eval loss noticeably below the starting loss (e.g. 1.0 vs 2.5)

---

## STEP 9 — Inference test

Point the inference config at your trained adapter:

```bash
# Edit configs/inference.yaml:
# inference.adapter_path: outputs/checkpoints/lora_bf16_baseline/final
```

Then:

```bash
python scripts/inference.py --config configs/inference.yaml --mode batch
```

**Expected output:** 3 prompts, each followed by a panel showing the raw
model output (text or JSON) and (when applicable) the parsed tool call.

Example for *"What's the weather like in Mumbai? Use celsius."*:

```
raw output: <tool_call>{"name": "get_weather", "arguments": {"city": "Mumbai", "unit": "celsius"}}</tool_call>

parsed tool calls:
[
  {
    "parsed": {"name": "get_weather", "arguments": {"city": "Mumbai", "unit": "celsius"}},
    "validation_categories": [],
    "validation_messages": []
  }
]
```

**What success looks like:** the model emits valid tool calls when it
should, and plain text when it shouldn't. The last prompt (`What's 2 + 2?`)
should produce text, NOT a tool call.

**Interactive mode:**
```bash
python scripts/inference.py --config configs/inference.yaml --mode interactive
```

---

## STEP 10 — BFCL evaluation

```bash
# Edit configs/eval_bfcl.yaml: set adapter_path the same way.
python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml
```

This shells out to the official `bfcl` CLI under the hood. It writes:

```
outputs/bfcl_results/    per-category prediction files
outputs/bfcl_metrics/    per-category score files + summary.json + failure_analysis.json
```

**Expected output (after several minutes):**
```
=== BFCL summary ===
Average accuracy: 0.62
  simple                 0.71
  parallel               0.55
  multiple               0.60

=== Failure analysis ===
   42  missing_arguments
   18  wrong_tool
   12  invalid_json
    6  hallucinated_arguments
```

**What success looks like:** the average accuracy should be at least as
high as the base Qwen3-8B baseline you can find on the BFCL leaderboard,
and (if your training data is good) noticeably higher.

**Compare runs:**
```bash
python scripts/compare_runs.py \
    --baseline outputs/bfcl_metrics/summary.json \
    --candidate outputs/bfcl_metrics/summary.json
```

(Pass two distinct summary files from separate runs to see deltas.)

---

## STEP 11 — Launch API server

```bash
python scripts/serve.py --config configs/inference.yaml
```

**Expected output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**Smoke-test:**
```bash
curl http://127.0.0.1:8000/health
```
→ `{"status":"ok","model":"Qwen/Qwen3-8B","adapter":"outputs/.../final"}`

```bash
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role":"user","content":"weather in Pune"}],
    "tools": [{"type":"function","function":{"name":"get_weather",
      "description":"Get weather","parameters":{"type":"object",
      "properties":{"city":{"type":"string"}},"required":["city"]}}}]
  }'
```

**Streaming:** add `"stream": true` and use an SSE-aware client.

---

## How to know the pipeline is working

| Stage | Signal you're on track |
|---|---|
| Preprocess | `kept > 0`, `rejected` tiny |
| Inspect | every example printed has `assistant` + `tool_calls` where you expect |
| Dry run | loss drops over 10 steps |
| Full train | eval_loss decreases monotonically (modulo noise) and ends below start |
| Inference | model emits `<tool_call>` (or fenced JSON) for tool-needing prompts |
| Inference (sanity) | model does NOT emit a tool call for "what's 2+2?" |
| BFCL | average accuracy on `simple` category > 0.6 for Qwen3-8B baseline; higher after fine-tune |
| API | `/health` returns the adapter path you set in the config |

### Did the adapter actually load?

Three quick checks:

1. The startup log line `Attaching adapter from: <path>` appears.
2. Inference output looks different from the base model on a few canonical
   prompts (compare with `inference.adapter_path: null`).
3. `ls outputs/checkpoints/<run>/final/` contains
   `adapter_model.safetensors` and `adapter_config.json`.

### Are the model outputs the right shape?

For Qwen3 / Qwen2.5: expect calls wrapped in `<tool_call>...</tool_call>`.
For other models: expect a fenced ```json block or a bare JSON object.

Either way, `validators/json_parser.py` will parse them. If
`validations: [invalid_json]` keeps appearing in your inference output,
your chat template isn't enforcing structure — see "Common failure modes."

---

## Minimal reproducible run

Goal: end-to-end pipeline working in **under 30 minutes** on a DGX Spark.

```bash
# (assume Step 1 — Step 3 done)

# 1) data
bash scripts/download_bfcl.sh
mkdir -p data/train/raw
cat > data/train/raw/toy.jsonl <<'EOF'
{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"Weather in Mumbai"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Mumbai\"}"}}]}]}
{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"Weather in Delhi"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Delhi\"}"}}]}]}
EOF

# 2) preprocess + inspect
python scripts/preprocess_data.py --config configs/base.yaml
python scripts/inspect_data.py --config configs/base.yaml --n 2

# 3) dry-run train
python scripts/train.py --config configs/train_dry_run.yaml

# 4) inference test against the dry-run adapter
python scripts/inference.py --config configs/inference.yaml \
    --mode batch \
    --adapter outputs/checkpoints/dry_run/final

# 5) BFCL on `simple` only (quick)
# edit configs/eval_bfcl.yaml: categories: [simple]
python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml
```

After this you've exercised every stage of the pipeline. The model won't
be good yet — that's what real training data + STEP 8 are for — but every
moving part has been verified.

---

## The four "named" workflows

### Quick-start (everything, end-to-end, tiny)
See [Minimal reproducible run](#minimal-reproducible-run).

### Full training run
```bash
python scripts/preprocess_data.py --config configs/base.yaml
python scripts/inspect_data.py --config configs/base.yaml
python scripts/train.py --config configs/train_lora_bf16.yaml
```

### Evaluation-only
(Assumes a trained adapter exists.)
```bash
# update configs/eval_bfcl.yaml: adapter_path: outputs/checkpoints/<run>/final
python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml
```

### Inference-only
```bash
# update configs/inference.yaml: adapter_path
python scripts/inference.py --config configs/inference.yaml --mode batch
# or
python scripts/serve.py --config configs/inference.yaml
```

---

## Architecture overview

See `docs/ARCHITECTURE.md` for the diagram. Quick mental model:

- **One YAML per recipe.** Every concrete config extends `base.yaml`.
- **One sub-package per pipeline stage.** Each has 1–3 files, all readable
  end-to-end in under 10 minutes.
- **Scripts are thin.** They load a config, call one function from
  `toolcall_lm.*`, and exit. Never put business logic in `scripts/`.
- **Validators run on both ends.** Pydantic validates training rows;
  jsonschema validates model outputs. Same idea, different timing.

---

## Extending this project

### Add a new dataset format

1. Edit `src/toolcall_lm/data/preprocess.py`.
2. Add `_convert_<name>(row)` returning a dict in the unified schema.
3. Add a branch to `_normalize_row()` that dispatches to it.
4. Add a test in `tests/test_dataset.py`.

### Add a new tool-call output format

If your model uses a different wrapper than `<tool_call>` or fenced JSON:

1. Edit `src/toolcall_lm/validators/json_parser.py`.
2. Add a new compiled regex and a branch in `parse_tool_calls()`.
3. Add a test in `tests/test_json_parser.py`.

### Swap the base model

Set `BASE_MODEL` in `.env` (or edit `model.name` in `configs/base.yaml`).
For non-Qwen models you may need to update `lora.target_modules` to match
the new architecture's layer names — print them via:

```python
model = AutoModelForCausalLM.from_pretrained(...)
for name, _ in model.named_modules(): print(name)
```

### Switch from LoRA to QLoRA

Use `configs/train_qlora.yaml` instead. Requires bitsandbytes — see
`docs/TROUBLESHOOTING.md`.

### Add a new evaluation benchmark

1. Add a new module under `src/toolcall_lm/eval/`.
2. Add a config under `configs/eval_<name>.yaml`.
3. Add a script under `scripts/eval_<name>.py`.

Keep the BFCL runner isolated — don't generalize prematurely.

### Add a new API endpoint

1. Define the request/response in `src/toolcall_lm/api/schemas.py`.
2. Add a route to `src/toolcall_lm/api/server.py`.

---

## Common failure modes

See `docs/TROUBLESHOOTING.md` for the full list. Highlights:

- **`torch.cuda.is_available() == False`** → wrong torch wheel; reinstall via
  the NVIDIA CUDA index URL.
- **bitsandbytes import error** → either build from source (ARM notes in
  TROUBLESHOOTING) or use the BF16 LoRA recipe.
- **Loss is NaN** → switch to BF16, lower `max_grad_norm` to 0.3, re-inspect
  data for empty messages.
- **OOM during training** → enable gradient checkpointing (already on);
  reduce batch size; switch to QLoRA.
- **Adapter loaded but no behavior change** → wrong adapter_path or you forgot
  to re-run inference; check the startup logs for "Attaching adapter from".
- **BFCL `accuracy = None`** → score files weren't produced; check the BFCL
  subprocess output for errors; verify `bfcl --version` runs.
- **Garbled tool calls** → the template isn't rendering tools; check
  `templates.py` falls back to manual rendering via `tool_format.py`.

---

## Scaling up after baseline works

Once the minimal pipeline works end-to-end:

### More data
- Start with [xLAM-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
  — it converts cleanly through our Alpaca-with-tool-call path.
- For multi-turn, try [ToolBench](https://github.com/OpenBMB/ToolBench)
  via the OpenAI-chat shape.
- Synthesize your own (next section).

### Longer / better training
- Raise `num_train_epochs` to 5-10; watch eval_loss for overfitting.
- Sweep `learning_rate` in `[1e-4, 2e-4, 5e-4]`.
- Sweep LoRA `r` in `{8, 16, 32, 64}`; higher r = more capacity, more drift.
- Add `packing: true` in `SFTConfig` once your dataset is large and uniform
  in length.

### Multi-GPU
- This repo runs single-GPU by default. For multi-GPU on DGX Spark
  multi-node setups, wrap the train command with `accelerate launch`:
  ```bash
  accelerate config        # answer the prompts once
  accelerate launch scripts/train.py --config configs/train_lora_bf16.yaml
  ```
- Switch optimizer to `adamw_bnb_8bit` for memory headroom.

### vLLM serving
- Merge the adapter: `python -c "from toolcall_lm.utils.checkpoint import merge_and_save_full; merge_and_save_full('Qwen/Qwen3-8B', 'outputs/checkpoints/.../final', 'outputs/merged_full')"`.
- Then point vLLM at `outputs/merged_full`. Configure `eval/bfcl_runner.py`
  with `backend: openai` and the vLLM OpenAI server URL.

### Structured decoding
- For strict-JSON outputs, integrate
  [outlines](https://github.com/dottxt-ai/outlines) or
  [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer).
- A natural place: `inference/engine.py`, behind a config flag.

### Synthetic data generation
- Use a strong teacher model (e.g. Claude or GPT-4) to fabricate
  high-quality tool-calling traces.
- Run them through `preprocess.py` exactly like any other source.
- See OSS recipes like LATS / Toolformer / Reflexion for sampling strategy.

### Curriculum fine-tuning
- Stage 1: train on `simple` only — easy single-tool calls.
- Stage 2: continue-train on `parallel + multiple` — multi-tool reasoning.
- Stage 3: continue-train on `irrelevance/relevance` — knowing when NOT to call.
- Save each stage's adapter; load the previous one as the starting point.

### Hyperparameter tuning
- Wrap `run_training` in an Optuna / Ray Tune sweep over LR, r, alpha.
- Use `WANDB_PROJECT` to keep runs separable.

---

That's the whole repo. The next step is yours: drop your training data
in, then walk Steps 1-11.
