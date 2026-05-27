# Architecture

This is a learning project. The architecture is intentionally over-modular for
its size so that each step is independently readable.

## Data flow

```
   .env / configs/*.yaml          ──┐
                                    │
                                    ▼
    raw/*.jsonl  ─►  preprocess.py  ─►  processed/train.jsonl
                                                 │
                                                 ▼
                                   data/dataset.py  (chat template,
                                                     tokenization,
                                                     train/val split)
                                                 │
                                                 ▼
                                    training/trainer.py  (TRL SFTTrainer
                                                          + PEFT LoRA)
                                                 │
                                                 ▼
                                outputs/checkpoints/<run>/final/
                                                 │
            ┌────────────────────────────────────┤
            ▼                                    ▼
    inference/engine.py                  eval/bfcl_runner.py
            │                                    │
            ├─► scripts/inference.py             ▼
            └─► api/server.py            outputs/bfcl_metrics/
```

## Why these boundaries

| Boundary | Reason |
|---|---|
| `preprocess` separate from `dataset` | preprocessing is per-row and source-specific; dataset building is per-batch and model-specific. They change for different reasons. |
| `prompt/templates` separate from `prompt/tool_format` | templates is a thin wrapper over HF's chat template; tool_format is a fallback for when the template ignores `tools=`. |
| `validators` separate from `data/schema` | `data/schema` validates training rows; `validators` validates model OUTPUTS. They share concepts (tool calls) but run at different stages. |
| `eval/bfcl_runner` is a CLI wrapper | when bfcl-eval bumps versions, only this file changes. |
| `inference/engine` shared by CLI + API | one model in memory, two transports. |

## Config inheritance

Every concrete config inherits from `base.yaml`:

```
base.yaml
   ▲
   ├── train_lora_bf16.yaml
   │       ▲
   │       └── train_dry_run.yaml
   ├── train_qlora.yaml
   ├── inference.yaml
   └── eval_bfcl.yaml
```

`extends:` deep-merges with parent. Lists are replaced, dicts merge.

## What lives where (one-liners)

- `src/toolcall_lm/utils/`: config loading, seeding, logging, IO, checkpoint
- `src/toolcall_lm/data/`: schema validation + preprocessing + HF Dataset build
- `src/toolcall_lm/prompt/`: chat template rendering + tool description fallback
- `src/toolcall_lm/validators/`: parse + check model JSON outputs
- `src/toolcall_lm/training/`: SFT trainer + LoRA/QLoRA config
- `src/toolcall_lm/inference/`: engine + CLI driver
- `src/toolcall_lm/api/`: FastAPI server
- `src/toolcall_lm/eval/`: BFCL runner + failure analysis + run comparison
- `src/toolcall_lm/tracking/`: W&B helpers
- `scripts/`: thin CLI wrappers — no business logic
- `tests/`: pytest sanity checks
