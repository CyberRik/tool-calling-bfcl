# xLAM Experiment 1 — Controlled Finetune Runbook

**Hypothesis:** Canonical function-calling supervision on xLAM improves parser stability and structured generation, with downstream effects on BFCL multi-turn categories — without ToolACE or synthetic stress data.

**Baseline reference (pre-train):**

| Category | Approx. accuracy |
|---|---|
| canonical single-turn FC | ~95% |
| multi_turn_base | ~34% |
| multi_turn_miss_param | ~24% |
| multi_turn_long_context | ~25% |

---

## 0. Remote host setup

```bash
ssh team-a@192.168.179.28
cd ~/ToolCallLM   # adjust if repo path differs
source .venv/bin/activate
```

Ensure `data/train/raw/` contains **only** `xlam.jsonl`. Move `toy.jsonl` out if present:

```bash
mkdir -p data/train/raw_disabled
mv data/train/raw/toy.jsonl data/train/raw_disabled/ 2>/dev/null || true
```

---

## 1. Dataset audit (Task 2)

```bash
python scripts/preprocess_data.py -c configs/base.yaml
python scripts/audit_xlam_dataset.py
python scripts/audit_xlam_dataset.py --token-stats --sample 2000
python scripts/inspect_data.py -c configs/base.yaml -n 2
```

**Expected:**

- `raw/`: only `xlam.jsonl` (60,000 lines)
- `processed/train.jsonl`: 60,000 lines, all 2-turn (user + assistant)
- No ToolACE references, no duplicates, no malformed rows
- Median trainable-token fraction typically 15–40% for single-turn FC (not <5%)

---

## 2. Training config review (Task 1)

Config: `configs/train_xlam_exp1.yaml`

| Setting | Value | Rationale |
|---|---|---|
| Quantization | none (BF16 LoRA) | Stable on DGX; no bnb ARM quirks |
| LoRA r / alpha | 16 / 32 | Standard 8B adapter recipe |
| LR | 2e-4 | PEFT default band |
| Warmup | 3% cosine | Mild stabilization |
| Effective batch | 16 (2 × 8 accum) | Matches train_lora_bf16 |
| max_steps | 800 | ~22% of one epoch; observable signal without full 3-epoch run |
| max_seq_length | 4096 | Unchanged from base |
| packing | false | Explicit pretokenized labels |
| masking | response_only | Unchanged |

**No changes needed** unless OOM (then: `per_device_train_batch_size: 1` or enable `train_qlora.yaml`).

---

## 3. Launch training (Task 3)

```bash
python scripts/train.py -c configs/train_xlam_exp1.yaml 2>&1 | tee outputs/logs/xlam_exp1_train.log
```

**Monitor** (`outputs/checkpoints/xlam_exp1/training.log`):

- train loss decreasing (not flat from step 1)
- grad norm stable, no NaNs
- eval_loss at steps 200/400/600/800
- VRAM via `nvidia-smi -l 5` in another terminal

**Checkpoints:** `outputs/checkpoints/xlam_exp1/checkpoint-*` and `final/`

**Red flags:** loss NaN, loss stuck >3.0 after 200 steps, repetition in saved generations, grad norm exploding.

---

## 4. Post-training sanity generations (Task 4)

```bash
python scripts/sanity_generate_exp1.py \
  --config configs/inference_xlam_exp1.yaml \
  --adapter outputs/checkpoints/xlam_exp1/final
```

Verify each scenario:

- `<tool_call>{...}</tool_call>` wrapper present
- Valid JSON inside tags
- No hallucinated tool names vs provided schema
- `irrelevant_query` produces no tool call (or refusal text)
- `has_unterminated_tool_call: false` on short prompts

---

## 5. BFCL evaluation (Task 5)

```bash
export TOOLCALL_LM_ADAPTER=outputs/checkpoints/xlam_exp1/final
python scripts/eval_bfcl.py -c configs/eval_xlam_exp1.yaml 2>&1 | tee outputs/logs/xlam_exp1_bfcl.log
```

Compare scores:

```bash
python scripts/compare_runs.py \
  --baseline outputs/bfcl_metrics_baseline/summary.json \
  --candidate outputs/bfcl_metrics_xlam_exp1/summary.json
```

**Priority categories:** `multi_turn_base`, `multi_turn_miss_param`, `multi_turn_long_context`, plus canonical (`simple_python`, `parallel`, `multiple`, `irrelevance`).

---

## 6. Failure taxonomy deltas (Task 6)

Failure analysis runs automatically when `run_failure_analysis: true` in `eval_xlam_exp1.yaml`.

Event logs: `outputs/bfcl_metrics_xlam_exp1/events/*.jsonl`

```bash
python scripts/compare_taxonomy_deltas.py \
  --baseline outputs/bfcl_metrics_baseline/failure_analysis.json \
  --candidate outputs/bfcl_metrics_xlam_exp1/failure_analysis.json
```

**Interpretation guide:**

| Delta | Meaning |
|---|---|
| `malformed_json` / `partial_json` down | Parser stability improved |
| `tool_hallucination` down | Schema adherence improved |
| `wrong_tool` down | Tool selection improved |
| `format_drift` down | Less prose wrapping |
| `multi_turn_*` accuracy up but `partial_json` flat | Persistence improved, parser unchanged |

Re-run failure analysis with events only:

```bash
python scripts/failure_analysis.py -c configs/eval_xlam_exp1.yaml \
  --events-dir outputs/bfcl_metrics_xlam_exp1/events
```

---

## 7. Analysis template (Task 7)

Fill after runs complete:

1. **Training stability:** loss curve, grad norms, any NaNs/OOM?
2. **Canonical vs robustness:** did `simple_python` saturate further while multi-turn moved?
3. **Multi-turn persistence:** Δ on `multi_turn_base`, `miss_param`, `long_context`?
4. **Parser robustness:** Δ on `malformed_json`, `partial_json`, `format_drift`?
5. **Failure distribution shift:** top 3 V2 categories that changed?
6. **Remaining bottlenecks:** categories still <30%?
7. **ToolACE justified?** Only if multi-turn/parser gaps remain after xLAM-only signal.

---

## File manifest (this experiment)

| File | Role |
|---|---|
| `configs/train_xlam_exp1.yaml` | Training recipe |
| `configs/eval_xlam_exp1.yaml` | BFCL + failure analysis |
| `configs/inference_xlam_exp1.yaml` | Sanity inference |
| `scripts/audit_xlam_dataset.py` | Dataset composition audit |
| `scripts/sanity_generate_exp1.py` | Post-train generation checks |
| `scripts/compare_taxonomy_deltas.py` | V1/V2 failure diff |
