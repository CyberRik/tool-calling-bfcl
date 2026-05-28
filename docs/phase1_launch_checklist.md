# Phase 1 Launch Checklist

**Goal**: First scientifically-valid BFCL experiment — xLAM + ToolACE Tier-1 mixture.  
**Config**: `configs/train_phase1.yaml`  
**Baselines**: multi_turn_base=34%, miss_func=38%, miss_param=24%, long_context=25%

---

## Pre-Launch (run in order)

### 1. Dataset build

```bash
# 1a. Analyze ToolACE and extract high-value subset
python scripts/analyze_toolace.py \
    --input data/toolace/raw/toolace.jsonl \
    --min-tus 0.30 \
    --output data/toolace/analyzed/toolace_highvalue.jsonl

# 1b. Contamination-aware split (loads real BFCL queries automatically)
python scripts/split_toolace.py \
    --input data/toolace/analyzed/toolace_highvalue.jsonl

# 1c. Verify split output
ls data/toolace/splits/
# Expected: toolace_train.jsonl, toolace_val.jsonl, toolace_test.jsonl, toolace_quarantine.jsonl

# 1d. Build Phase 1 training JSONL
python -m toolcall_lm.training.build_phase1_dataset \
    --xlam-processed <path_to_xlam_processed.jsonl> \
    --toolace-train data/toolace/splits/toolace_train.jsonl
# Writes to: data/train/processed/train.jsonl (trainer.py's expected path)
```

### 2. Split verification

After `split_toolace.py`, confirm in the printed summary:

- [ ] BFCL queries loaded > 1000 (currently 1161)
- [ ] Quarantine count reported (even if 0 — confirms contamination check ran)
- [ ] Train / val / test sizes printed
- [ ] Purity leaks: `Result: CLEAN`
- [ ] At least some Tier-1 `basic_reinjection` rows in train split

After `build_phase1_dataset`:

- [ ] ToolACE rows > 0 in log
- [ ] ToolACE assistant token fraction < 0.08
- [ ] Mean ESD ≥ 0.35
- [ ] No warnings about reinjection loss

### 3. Overfit single-batch test

**Purpose**: verify masking, tokenizer, DataCollator, and gradient flow before GPU-scale run.

```bash
# Edit configs/train_phase1.yaml temporarily:
#   overfit_single_batch: true

python scripts/train.py --config configs/train_phase1.yaml
```

**Expected log output**:

```
OVERFIT EXAMPLE — source=toolace  subset_type=basic_reinjection  reinjection_cycles=1
OVERFIT EXAMPLE — assistant tokens: N  (XX.X%)
OVERFIT SANITY — step=1   initial loss: ~3.5–5.0
OVERFIT SANITY — step=5   loss: ~1.0–2.0
OVERFIT SANITY — step=20  loss: ~0.01–0.05
OVERFIT SANITY — PASS: loss converged to X.XXXX (< 0.10 threshold)
```

**Failure signals** (stop and fix before proceeding):

- Final loss > 0.10 → masking broken (labels not -100 on non-assistant tokens)
- Final loss stays flat → DataCollator padding labels incorrectly
- Assistant fraction < 5% → ToolACE row not first; reorder JSONL or check data build
- 0 reinjection cycles on overfit example → xLAM row selected; put ToolACE rows first

Reset `overfit_single_batch: false` before the real run.

---

## Launch

```bash
python scripts/train.py --config configs/train_phase1.yaml
```

### Startup log expectations

Within the first 30 seconds, confirm in `outputs/checkpoints/phase1_xlam_toolace_tier1/training.log`:

```
PHASE 1 STARTUP — DATASET COMPOSITION
  xLAM rows             : ~58000
  ToolACE rows          : ~500
  Train examples        : ~55000
  Val examples          : ~2900
Trainable parameters: XXXXXX / XXXXXXXXX (X.XXXX%)
```

Warnings to act on immediately:

| Warning | Action |
|---------|--------|
| `No ToolACE rows in Phase 1 JSONL` | Re-run build_phase1_dataset |
| `ToolACE truncation lost reinjection cycles` | Investigate long ToolACE rows; consider max_seq_length=8192 |
| `assistant fraction < 5%` | Check DataCollator, labels masking |
| `Trainable fraction > 5%` | Check modules_to_save |

---

## BFCL Evaluation

**Do not use eval_loss to select checkpoints. BFCL is the source of truth.**

After training completes (or while it runs for mid-run checks):

```bash
python scripts/run_phase1_bfcl_eval.py \
    --run-dir outputs/checkpoints/phase1_xlam_toolace_tier1
```

This evaluates all `checkpoint-*` and `final/` directories, caches results, and prints:

```
Checkpoint                       multi_turn_base  miss_func  miss_param  long_context   Avg
[baseline Qwen3-8B]                       34.0%     38.0%      24.0%        25.0%     30.3%
checkpoint-100                            XX.X%     XX.X%      XX.X%        XX.X%     XX.X%
...
final                                     XX.X%     XX.X%      XX.X%        XX.X%     XX.X%
```

### Checkpoint selection

Pick the checkpoint with the **highest average across all four categories**, not the one with lowest eval_loss.

---

## Rollback Criteria

Stop training and investigate immediately if any of the following occur:

| Signal | Threshold | Meaning |
|--------|-----------|---------|
| BFCL single-turn drop | > 3 pp from baseline | Parser degradation from ToolACE |
| BFCL miss_param | No improvement after epoch | Reinjection signal not reaching model |
| Any BFCL category | Drop > 5 pp | Catastrophic; abort and rollback to Phase 0 checkpoint |
| Overfit test final loss | > 0.1 | Masking broken; do not launch |
| eval_loss diverges | Increases after step 200 | LR too high; reduce to 5e-5 |

**Rollback**: use the last Phase 0 (xLAM-only) checkpoint as the baseline. Phase 0 adapter is the safe state.

---

## Quick Reference

| Step | Command |
|------|---------|
| Analyze ToolACE | `python scripts/analyze_toolace.py --min-tus 0.30 ...` |
| Split | `python scripts/split_toolace.py` |
| Build Phase 1 | `python -m toolcall_lm.training.build_phase1_dataset ...` |
| Overfit test | `overfit_single_batch: true` in config, then `python scripts/train.py` |
| Train | `python scripts/train.py --config configs/train_phase1.yaml` |
| BFCL eval | `python scripts/run_phase1_bfcl_eval.py --run-dir ...` |
