# Experiments Reference

Single source of truth for every supported training mode, dataset build step,
evaluation command, and checkpoint workflow. All commands run from the repo root.

---

## Prerequisites

Copy `.env.example` to `.env` and set `HF_HOME`, `DATA_DIR`, `OUTPUT_DIR`, and
(optionally) `HUGGINGFACE_TOKEN` and `WANDB_API_KEY`.

Verify the environment before any heavy script:

```bash
python scripts/verify_env.py                  # baseline (BF16 path)
python scripts/verify_env.py --quant-mode nf4 # also checks bitsandbytes + CUDA
```

---

## Repository training modes

| Mode | Config | Quant | VRAM (Qwen3-8B) | Runtime (est.) | Use case |
|---|---|---|---|---|---|
| BF16 LoRA | `train_lora.yaml` | none | ~22 GB | 3–6 h / epoch | Default. No bitsandbytes. DGX Spark fits easily in 128 GB unified memory. |
| NF4 QLoRA | `train_qlora.yaml` | NF4 | ~10–14 GB | 4–8 h / epoch | VRAM-constrained GPU or larger base models. Requires bitsandbytes. |
| xLAM-only control | `train_xlam_exp1.yaml` | none | ~22 GB | ~2 h (800 steps) | Exp 1 baseline: pure xLAM FC supervision, no ToolACE, methodologically clean. |
| ToolACE Phase 1 | `train_phase1.yaml` | none | ~22 GB | 1–2 h (1 epoch) | xLAM + ToolACE Tier-1 (`basic_reinjection`). Parser-stability-first. Lower LR (1e-4). |
| BF16 dry run | `train_lora_dry_run.yaml` | none | ~22 GB | < 5 min | Validates BF16 path: model loads, LoRA attaches, one optimizer step completes. |
| QLoRA dry run | `train_qlora_dry_run.yaml` | NF4 | ~10–14 GB | < 5 min | Validates QLoRA path: 4-bit quantization, `prepare_model_for_kbit_training`. |
| Smoke test | `train_dry_run.yaml` | none | ~22 GB | 1–2 min | Quick end-to-end pipeline check (64 examples, 10 steps). |
| GPU sanity | `sanity_gpu.yaml` | none | ~22 GB | ~5 min | 100 steps, 200 examples. Verify gradient flow and loss decrease on the target machine. |
| BF16 alias | `train_lora_bf16.yaml` | none | ~22 GB | same as BF16 LoRA | Backward-compatibility stub. All settings live in `train_lora.yaml`. New runs should use that directly. |

---

## Config hierarchy

```
base.yaml                       # seed, paths, model, tokenizer, masking, data, xlam, toolace
└── train_common.yaml           # LoRA architecture, training schedule, eval cadence
    ├── train_lora.yaml         # BF16-specific: optimizer, batch sizes, grad clip
    │   ├── train_lora_bf16.yaml        # alias only — points to train_lora.yaml
    │   ├── train_lora_dry_run.yaml     # 32 examples, 10 steps, no save/eval
    │   ├── train_dry_run.yaml          # 64 examples, 10 steps, no save/eval
    │   ├── train_xlam_exp1.yaml        # xLAM-only, 800 steps
    │   ├── train_phase1.yaml           # xLAM + ToolACE Phase 1, 1 epoch
    │   └── sanity_gpu.yaml             # 200 examples, 100 steps
    └── train_qlora.yaml        # NF4-specific: quantization block, paged optimizer
        └── train_qlora_dry_run.yaml    # 32 examples, 10 steps, no save/eval

base.yaml
├── eval_bfcl.yaml              # BFCL runner settings
│   └── eval_xlam_exp1.yaml    # post-Exp-1 evaluation overrides
└── inference.yaml              # inference CLI + API server
```

`extends:` is resolved by `src/toolcall_lm/utils/config.py`. Each config only
overrides the keys it changes; everything else inherits from the parent.

---

## Dataset build commands

### 1. Download datasets

```bash
# xLAM-60k — writes to data/xlam/raw/xlam-function-calling-60k.jsonl
python scripts/download_xlam.py

# ToolACE — writes to data/toolace/raw/toolace.jsonl
python scripts/download_toolace.py

# BFCL benchmark data — sparse clone of gorilla repo into data/bfcl/
# NOTE: download_bfcl.sh is marked outdated (v4 format). Use bfcl-eval
# package's bundled data or clone gorilla manually.
bash scripts/download_bfcl.sh
```

### 2. Preprocess (xLAM-only or simple mix)

Place raw JSONL files into `data/train/raw/`, then:

```bash
python scripts/preprocess_data.py --config configs/base.yaml
```

- **Input:** all `*.jsonl` files under `data/train/raw/`
- **Output:** `data/train/processed/train.jsonl`
- **Drops:** rows that fail schema validation (prints rejection summary)

To include xLAM:

```bash
cp data/xlam/raw/xlam-function-calling-60k.jsonl data/train/raw/xlam.jsonl
python scripts/preprocess_data.py --config configs/base.yaml
```

### 3. Phase 1 dataset (xLAM + ToolACE Tier-1)

Phase 1 requires three steps before calling `build_phase1_dataset`:

```bash
# Step 1 — Annotate ToolACE trajectories
python scripts/analyze_toolace.py \
    --input data/toolace/raw/toolace.jsonl \
    --output data/toolace/analyzed/toolace_analyzed.jsonl \
    --min-tus 0.30

# Step 2 — Contamination-aware train/val/test split
python scripts/split_toolace.py \
    --input  data/toolace/analyzed/toolace_analyzed.jsonl \
    --bfcl-data-dir data/bfcl/berkeley-function-call-leaderboard/data \
    --output-dir data/toolace/splits \
    --train-ratio 0.90 --val-ratio 0.05 --test-ratio 0.05 \
    --seed 1234

# Step 3 — Build blended Phase 1 JSONL
python -m toolcall_lm.training.build_phase1_dataset \
    --xlam-processed data/train/processed/train.jsonl \
    --toolace-train  data/toolace/splits/toolace_train.jsonl
```

- **Input:** processed xLAM JSONL + ToolACE train split
- **Output:** `data/train/processed/train.jsonl` (overwritten with the blended set)
- **Artifacts:** the ToolACE splits in `data/toolace/splits/`

### 4. Dataset blending (generic recipe)

For custom mixes, edit `configs/blend_recipe.yaml` then:

```bash
python scripts/blend_datasets.py --recipe configs/blend_recipe.yaml
```

---

## Training commands

### BF16 LoRA (default)

```bash
python scripts/train.py --config configs/train_lora.yaml
```

Checkpoint written to `outputs/checkpoints/lora_baseline/`.

### QLoRA (NF4)

```bash
python scripts/train.py --config configs/train_qlora.yaml
```

Checkpoint written to `outputs/checkpoints/qlora_baseline/`.

### BF16 dry run (< 5 min)

```bash
python scripts/train.py --config configs/train_lora_dry_run.yaml
```

Validates: model loads, LoRA attaches, optimizer steps, adapter writes to
`outputs/checkpoints/lora_dry_run/final/`. No checkpoint saved (`save_strategy: "no"`).

### QLoRA dry run (< 5 min)

```bash
python scripts/train.py --config configs/train_qlora_dry_run.yaml
```

Same as above but exercises 4-bit quantization. Requires bitsandbytes.
Adapter written to `outputs/checkpoints/qlora_dry_run/final/`.

### Smoke test (1–2 min)

```bash
python scripts/train.py --config configs/train_dry_run.yaml
```

Fastest end-to-end check. 64 examples, 10 steps. No eval, no save.

### GPU gradient-flow sanity (~ 5 min)

```bash
python scripts/train.py --config configs/sanity_gpu.yaml
```

200 examples, 100 steps. Loss should decrease monotonically. No eval, no save.

### xLAM-only control (Experiment 1)

```bash
python scripts/train.py --config configs/train_xlam_exp1.yaml
```

800 steps at effective batch 16. Checkpoint written to
`outputs/checkpoints/xlam_exp1/`. Best checkpoint selected by `eval_loss`.

### Phase 1 (xLAM + ToolACE Tier-1)

Build the Phase 1 dataset first (see above), then:

```bash
python scripts/train.py --config configs/train_phase1.yaml
```

1 epoch, lr=1e-4. Checkpoints every 100 steps (5 kept) to
`outputs/checkpoints/phase1_xlam_toolace_tier1/`. Best checkpoint is selected
by BFCL accuracy (not `eval_loss`) — see the checkpoint evaluation section below.

---

## Checkpoint merge commands

Training saves only the LoRA adapter (~100–500 MB) plus the tokenizer.
For deployment to vLLM or any runtime that doesn't speak PEFT, merge the
adapter into the base weights to produce a single full-precision model (~16 GB).

**Merge via Python (no separate merge script exists):**

```python
from toolcall_lm.utils.checkpoint import merge_and_save_full

merge_and_save_full(
    base_model_name="Qwen/Qwen3-8B",
    adapter_path="outputs/checkpoints/lora_baseline/final",
    output_dir="outputs/merged/lora_baseline",
    torch_dtype="bfloat16",
)
```

- **Input:** adapter directory (contains `adapter_config.json` + `adapter_model.safetensors`)
- **Output:** full model in `outputs/merged/<name>/` (safe-serialization `.safetensors`)
- **Note:** merge runs on CPU (`device_map="cpu"`) to avoid GPU OOM during the
  merge step; this is slower but safe.

For quick inference **without** a full merge, set `merge_adapter: false` in
`configs/inference.yaml` and point `adapter_path` at the checkpoint directory.
The adapter attaches at load time.

---

## BFCL evaluation commands

### Single-turn BFCL (xLAM Exp 1)

Edit `configs/eval_xlam_exp1.yaml` to set `adapter_path`, then:

```bash
python scripts/eval_bfcl.py --config configs/eval_xlam_exp1.yaml
```

Default categories: `simple_python`, `parallel`, `multiple`, `parallel_multiple`,
`irrelevance`, `live_relevance`, `live_simple`, `live_multiple`.

Results written to `outputs/bfcl_results_xlam_exp1/`.
Metrics written to `outputs/bfcl_metrics_xlam_exp1/`.

To override the adapter path without editing the config:

```bash
TOOLCALL_LM_ADAPTER=outputs/checkpoints/xlam_exp1/final \
    python scripts/eval_bfcl.py --config configs/eval_xlam_exp1.yaml
```

### Multi-turn BFCL (Phase 1 / baseline)

Edit `configs/eval_bfcl.yaml` to set `adapter_path`, then:

```bash
python scripts/eval_bfcl.py --config configs/eval_bfcl.yaml
```

Default categories: `multi_turn_base`, `multi_turn_miss_func`,
`multi_turn_miss_param`, `multi_turn_long_context`.

Results written to `outputs/bfcl_results_fintuned_onlyXLAM_multiturn/`.

### Checkpoint comparison workflow (Phase 1)

Evaluate every saved checkpoint in a run and print a delta table vs. the
Qwen3-8B baseline (multi-turn: 34% / 38% / 24% / 25%):

```bash
# Evaluate all checkpoints (runs BFCL generate + evaluate for each)
python scripts/run_phase1_bfcl_eval.py \
    --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1

# Evaluate a single checkpoint
python scripts/run_phase1_bfcl_eval.py \
    --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1 \
    --checkpoint checkpoint-500

# Print cached table without re-running inference
python scripts/run_phase1_bfcl_eval.py \
    --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1 \
    --table-only

# Override eval config (default: configs/eval_bfcl.yaml)
python scripts/run_phase1_bfcl_eval.py \
    --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1 \
    --config configs/eval_bfcl.yaml \
    --output-dir outputs/phase1_bfcl
```

### Compare two BFCL runs

```bash
python scripts/compare_runs.py \
    --baseline  outputs/bfcl_metrics_baseline/bfcl_summary.json \
    --candidate outputs/bfcl_metrics_xlam_exp1/bfcl_summary.json
```

Green deltas are wins; red deltas are regressions.

---

## Typical experiment workflow

```
1. Verify environment
   python scripts/verify_env.py

2. Download datasets
   python scripts/download_xlam.py
   python scripts/download_toolace.py   # for Phase 1 only

3. Preprocess
   cp data/xlam/raw/xlam-function-calling-60k.jsonl data/train/raw/xlam.jsonl
   python scripts/preprocess_data.py --config configs/base.yaml

4. Smoke test (optional — < 2 min)
   python scripts/train.py --config configs/train_dry_run.yaml

5. Dry run (< 5 min)
   python scripts/train.py --config configs/train_lora_dry_run.yaml

6. Full training run
   python scripts/train.py --config configs/train_lora.yaml
   # OR
   python scripts/train.py --config configs/train_xlam_exp1.yaml

7. Evaluate with BFCL
   python scripts/eval_bfcl.py --config configs/eval_xlam_exp1.yaml

8. Compare against baseline or previous run
   python scripts/compare_runs.py \
       --baseline  outputs/bfcl_metrics_baseline/bfcl_summary.json \
       --candidate outputs/bfcl_metrics_xlam_exp1/bfcl_summary.json

9. (Optional) Merge adapter for deployment
   python -c "
   from toolcall_lm.utils.checkpoint import merge_and_save_full
   merge_and_save_full('Qwen/Qwen3-8B',
                       'outputs/checkpoints/xlam_exp1/final',
                       'outputs/merged/xlam_exp1')
   "
```

For Phase 1 (multi-turn), insert the ToolACE dataset build steps between 2 and 3,
and replace step 7 with `run_phase1_bfcl_eval.py`.

---

## Troubleshooting

**bitsandbytes missing / build fails on ARM**
QLoRA requires bitsandbytes. On DGX Spark (ARM64) the pip wheel may not work;
build from source (see `docs/TROUBLESHOOTING.md`) or switch to the BF16 LoRA
path (`configs/train_lora.yaml`) which has no bitsandbytes dependency.

**CUDA mismatch / torch not compiled with CUDA**
Use the NVIDIA ARM CUDA wheel index:
```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
```
Then re-run `python scripts/verify_env.py`.

**OOM during training**
In order: enable `gradient_checkpointing: true` → lower batch size → switch to
`train_qlora.yaml` → lower `max_seq_length` to 2048.

**Tokenizer mismatch / "size mismatch" loading adapter**
Load the tokenizer that was saved alongside the adapter, not the base-model
tokenizer. `InferenceEngine` does this automatically. For custom scripts, pass
`tokenizer=` to `load_model_with_adapter`.

**"Processed file not found"**
Run `python scripts/preprocess_data.py --config configs/base.yaml`. Place raw
JSONL in `data/train/raw/` first.

**Windows `UnicodeDecodeError` (cp1252) when importing TRL**
Set `PYTHONUTF8=1` before starting Python (in your shell, not `.env`):
```powershell
$env:PYTHONUTF8 = "1"
python scripts/train.py --config configs/train_lora.yaml
```
Training via `scripts/train.py` patches this automatically via the
`toolcall_lm` bootstrap import.

**Adapter merge issues**
Merge runs on CPU by default. If the merge OOMs (unlikely at 8B), add
`device_map="auto"` to the `load_model_with_adapter` call — but note this
distributes across GPUs and requires all GPUs to have enough VRAM for the
full BF16 model.

**BFCL parser failures (format mismatch)**
`eval_bfcl.yaml` sets `bfcl_model_name: "Qwen/Qwen3-8B"` (the base, not `-FC`).
Using the `-FC` variant selects the Hermes/OpenAI-style handler which does not
match our `<tool_call>` tag format; every prediction will fail. Do not change
this field unless you change the model family.

**Loss is NaN**
Most common causes: fp16 instead of bf16 (`bf16: true` in config), gradient
explosion (lower `max_grad_norm` to 0.3), or corrupted training data (inspect
with `python scripts/inspect_data.py`).
