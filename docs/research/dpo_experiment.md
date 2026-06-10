# DPO Preference-Alignment Experiment (Stage 2)

**Status:** Implementation complete. Smoke/eval pending.
**Type:** Technical research note · **Last updated:** 2026-06-08

---

## 1. Motivation

SFT teaches the model to *imitate* correct tool calls but never explicitly
*penalizes* the failure modes that dominate our error analysis:

- argument hallucination (inventing params not asked for),
- missing required arguments,
- wrong-tool selection (`docs/sheets/sheet5_key_findings.csv` F5: `live_relevance`
  −18.75 pp in EXP-2).

DPO ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)) directly pushes
the policy's log-probabilities away from "rejected" responses relative to a
frozen reference, which targets exactly these behaviors. This is Phase 3 of
`docs/ROADMAP-tool-caller-strategy.md`.

## 2. Design (removable add-on)

New files only — nothing in the SFT/eval path imports them:

| File | Role |
|------|------|
| `src/toolcall_lm/data/preference_builder.py` | corrupt ground-truth `tool_calls` → preference pairs |
| `scripts/build_preference_data.py` | CLI to build `dpo_pairs.jsonl` |
| `src/toolcall_lm/training/dpo_trainer.py` | `run_dpo_training(cfg)` via TRL `DPOTrainer` |
| `scripts/train_dpo.py` | CLI entry point (mirrors `train.py`) |
| `configs/train_dpo.yaml`, `…_dry_run.yaml`, `eval_dpo_bfcl.yaml` | recipes |

**Removal:** delete the files above + `data/train/preference/` +
`outputs/checkpoints/dpo_*` + `outputs/merged_dpo_*`. Zero impact on `master`.

### Preference data — programmatic corruption

For each processed row we take the first assistant turn with structured
`tool_calls` as **chosen**, deep-copy it, and apply one corruption to produce
**rejected**:

- `drop_required_arg` — remove a (preferably required) argument
- `hallucinate_arg` — add a key absent from the tool schema
- `swap_tool` — replace the function name with another tool's name
- `corrupt_value` — change an argument value to a different in-type value

> **Format note (important).** The EXP-3 model emits Qwen3 **XML**
> (`<think>…</think>` + `<tool_call>{json}</tool_call>`), *not* BFCL `[func()]`
> strings. We corrupt the structured `tool_calls` and re-render `chosen`/`rejected`
> through the **merged checkpoint's own tokenizer**, so the pairs match the SFT
> output format byte-for-byte. Output is pre-rendered standard DPO
> (`prompt`/`chosen`/`rejected` strings) so TRL never re-applies a template.

### DGX-Spark memory optimization

Start from the **merged full model** + attach a fresh LoRA via `peft_config`.
TRL uses the base with the adapter **disabled** as the implicit reference → only
one 16 GB model resident (no second reference model). Confirm with `nvidia-smi`
during the dry run.

## 3. Hyperparameters

`beta=0.1`, `loss_type=sigmoid`, `lr=5e-5` (≪ SFT's 2e-4), 1 epoch, LoRA r=16,
eff. batch 16, `max_length=4096`, bf16, gradient checkpointing on,
`torch_compile=false`. (TRL 1.5.1 `DPOConfig` has no `max_prompt_length`;
prompts are short because we target the first tool-call turn.)

## 4. Run sequence

```bash
python scripts/build_preference_data.py --config configs/train_dpo.yaml \
    --input data/train/processed/train_with_toolmind_10k.jsonl \
    --out data/train/preference/dpo_pairs.jsonl
python scripts/train_dpo.py --config configs/train_dpo_dry_run.yaml   # 20-step smoke
python scripts/train_dpo.py --config configs/train_dpo.yaml           # full run
python scripts/merge_adapter.py \
    outputs/merged_toolmind_exp3_step600 \
    outputs/checkpoints/dpo_toolmind_exp3/final \
    outputs/merged_dpo_toolmind_exp3
python scripts/eval_bfcl.py --config configs/eval_dpo_bfcl.yaml
```

## 5. Decision criteria

- **Win:** hallucination/irrelevance/`live_relevance` up; single-turn FC not
  regressed > 2 pp → keep DPO; consider GRPO follow-up.
- **Mode collapse** (single-turn drops, format breaks): raise `beta` → 0.3, drop
  `lr` → 1e-5, rerun (mirrors ROADMAP rollback).
- **No movement:** revisit corruption mix / consider teacher-generated pairs.

## 6. Risks

- `eval_loss`/reward metrics are diagnostic only; BFCL is the decision metric.
- Pairs are synthetic corruptions, not natural negatives — they target *format*
  failure modes well but not nuanced clarification behavior (a v2 teacher-pair
  pass could add that).
