# Tool-Calling Configuration README

This document condenses all configuration files in this folder into one reference.
It is written for a model that needs to understand the training, evaluation, inference, and data-prep setup from a single markdown file.

## How the config system works

- Each file can `extends:` a parent config.
- Child keys override parent keys.
- Nested dictionaries are merged recursively.
- Lists and scalar values replace the parent value.
- Unless a file says otherwise, it inherits the full chain above it.

## Inheritance map

| File | Parent | Purpose |
|---|---|---|
| `base.yaml` | `none` | Shared defaults for all other configs. |
| `blend_recipe.yaml` | `none` | Dataset mixing recipe used before preprocessing. |
| `train_common.yaml` | `base.yaml` | Shared LoRA training defaults for BF16 and QLoRA. |
| `train_lora.yaml` | `train_common.yaml` | BF16 LoRA baseline training recipe. |
| `train_qlora.yaml` | `train_common.yaml` | QLoRA 4-bit training recipe. |
| `train_lora_bf16.yaml` | `train_lora.yaml` | Named alias for the BF16 LoRA baseline. |
| `train_phase1.yaml` | `train_lora.yaml` | First phase xLAM + ToolACE training run. |
| `train_xlam_exp1.yaml` | `train_lora.yaml` | Controlled xLAM-only experiment. |
| `train_blended_exp2.yaml` | `train_lora_bf16.yaml` | Blended xLAM + ToolACE experiment with schema dropout. |
| `train_dry_run.yaml` | `train_lora.yaml` | Small BF16 dry run for pipeline checks. |
| `train_lora_dry_run.yaml` | `train_lora.yaml` | Tiny BF16 LoRA dry run. |
| `train_qlora_dry_run.yaml` | `train_qlora.yaml` | Tiny QLoRA dry run. |
| `sanity_gpu.yaml` | `train_dry_run.yaml` | Very small GPU sanity check run. |
| `eval_bfcl.yaml` | `base.yaml` | BFCL evaluation baseline. |
| `eval_xlam_exp1.yaml` | `eval_bfcl.yaml` | BFCL eval for xLAM-only experiment. |
| `eval_blended_exp2.yaml` | `eval_bfcl.yaml` | BFCL eval for blended experiment. |
| `inference.yaml` | `base.yaml` | Inference settings for CLI and API. |
| `inference_xlam_exp1.yaml` | `inference.yaml` | Inference settings for xLAM exp1 adapter. |

## Shared baseline values

### `base.yaml`

| Parameter | Value | Meaning |
|---|---|---|
| `seed` | `42` | Global random seed for dataset splits and training reproducibility. |
| `paths.data_dir` | `./data` | Root data directory. |
| `paths.output_dir` | `./outputs` | Root output directory. |
| `paths.bfcl_data` | `./data/bfcl` | BFCL benchmark data directory. |
| `paths.train_raw` | `./data/train/raw` | Raw training JSONL input directory. |
| `paths.train_processed` | `./data/train/processed` | Processed training data directory. |
| `paths.checkpoints` | `./outputs/checkpoints` | Training checkpoint output path. |
| `paths.logs` | `./outputs/logs` | Training log output path. |
| `model.name` | `Qwen/Qwen3-8B` | Base Hugging Face model identifier. |
| `model.dtype` | `bfloat16` | Default dtype for non-quantized loading. |
| `model.attn_implementation` | `sdpa` | Attention backend used by the model loader. |
| `model.trust_remote_code` | `true` | Allows custom model code from the Hugging Face repo. |
| `tokenizer.padding_side_train` | `right` | Padding side for training. |
| `tokenizer.padding_side_infer` | `left` | Padding side for inference. |
| `tokenizer.max_seq_length` | `2048` | Token length cap; longer examples are dropped. |
| `tokenizer.pad_token` | `<|endoftext|>` | Padding token used without resizing vocab. |
| `masking.response_only` | `true` | Train only on assistant / response spans. |
| `data.val_fraction` | `0.05` | Validation split fraction. |
| `data.drop_overlong` | `true` | Drop examples longer than the max sequence length. |
| `data.split_seed` | `1234` | Seed used when splitting train vs validation. |
| `data.schema_jitter_probability` | `0.5` | Probability of alternating schema rendering style during preprocessing. |
| `toolace.hf_dataset` | `Team-ACE/ToolACE` | Hugging Face dataset name for ToolACE. |
| `toolace.raw_cache` | `./data/toolace/raw/toolace.jsonl` | Cache path for downloaded ToolACE JSONL. |
| `toolace.enabled` | `false` | Documentation-only flag; not wired into training by itself. |
| `xlam.hf_dataset` | `Salesforce/xlam-function-calling-60k` | Hugging Face dataset name for xLAM. |
| `xlam.raw_cache` | `./data/xlam/raw/xlam-function-calling-60k.jsonl` | Cache path for downloaded xLAM JSONL. |
| `xlam.enabled` | `false` | Documentation-only flag; not wired into training by itself. |

### `train_common.yaml`

This file sits between `base.yaml` and the BF16 / QLoRA training recipes.

| Parameter | Value | Meaning |
|---|---|---|
| `quantization.mode` | `none` | Default quantization mode for BF16-style training. |
| `lora.r` | `16` | LoRA rank. |
| `lora.alpha` | `32` | LoRA scaling factor. |
| `lora.dropout` | `0.05` | Dropout inside LoRA adapters. |
| `lora.bias` | `none` | Whether to train bias terms. |
| `lora.target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | Modules that receive LoRA adapters. |
| `lora.task_type` | `CAUSAL_LM` | PEFT task type. |
| `train.num_train_epochs` | `3` | Default number of epochs. |
| `train.lr_scheduler_type` | `cosine` | Learning-rate scheduler. |
| `train.warmup_ratio` | `0.03` | Warmup ratio before the main schedule. |
| `train.weight_decay` | `0.0` | Weight decay. |
| `train.bf16` | `true` | Enable BF16 training. |
| `train.fp16` | `false` | Enable FP16 training. |
| `train.gradient_checkpointing` | `true` | Save memory by recomputing activations. |
| `train.logging_steps` | `10` | Log every N steps. |
| `train.report_to` | `none` | Experiment trackers to report to. |
| `train.seed` | `42` | Training seed. |
| `train.dataloader_num_workers` | `2` | DataLoader worker count. |
| `train.overfit_single_batch` | `false` | Debug mode that overfits one batch. |
| `train.eval_strategy` | `steps` | Evaluation cadence. |
| `train.eval_steps` | `100` | Evaluation interval in steps. |
| `train.save_strategy` | `steps` | Checkpoint save cadence. |
| `train.save_steps` | `200` | Checkpoint save interval. |
| `train.save_total_limit` | `3` | Max number of saved checkpoints. |
| `train.load_best_model_at_end` | `false` | Reload the best checkpoint at the end. |
| `train.metric_for_best_model` | `eval_loss` | Metric used to decide the best checkpoint. |
| `train.greater_is_better` | `false` | Whether larger metric values are better. |
| `tracking.use_wandb` | `false` | Enable Weights & Biases. |
| `tracking.project` | `toolcall_lm` | W&B project name. |
| `tracking.tags` | `` | Default tracking tags. |

## Training recipes at a glance

| File | Quantization | Batch / Accum | Optimizer | Key intent |
|---|---|---|---|---|
| `train_lora.yaml` | none | 2 / 8 (effective batch 16) | adamw_torch | BF16 LoRA baseline |
| `train_qlora.yaml` | nf4 + double quant | 4 / 4 (effective batch 16) | paged_adamw_8bit | Memory-efficient QLoRA baseline |
| `train_lora_bf16.yaml` | none | 2 / 8 (effective batch 16) | adamw_torch | Alias of BF16 LoRA baseline |
| `train_phase1.yaml` | none | 2 / 8 (effective batch 16) | adamw_torch | First experimental phase on xLAM + ToolACE |
| `train_xlam_exp1.yaml` | none | 2 / 8 (effective batch 16) | adamw_torch | Controlled xLAM-only experiment |
| `train_blended_exp2.yaml` | none | 2 / 8 (effective batch 16) | adamw_torch | Blended xLAM + ToolACE experiment |
| `train_dry_run.yaml` | none | 1 / 1 (effective batch 1) | adamw_torch | Tiny pipeline validation |
| `train_lora_dry_run.yaml` | none | 1 / 1 (effective batch 1) | adamw_torch | Tiny BF16 LoRA pipeline validation |
| `train_qlora_dry_run.yaml` | nf4 + double quant | 1 / 1 (effective batch 1) | paged_adamw_8bit | Tiny QLoRA pipeline validation |
| `sanity_gpu.yaml` | none | 1 / 1 (effective batch 1) | adamw_torch | GPU sanity check |

## File-by-file details

### `base.yaml`

Purpose: Shared defaults for all other configs.
Inherits from: none

Direct settings:

- `seed` = `42`
- `paths` = ```yaml
data_dir: ./data
output_dir: ./outputs
bfcl_data: ./data/bfcl
train_raw: ./data/train/raw
train_processed: ./data/train/processed
checkpoints: ./outputs/checkpoints
logs: ./outputs/logs
```
- `model` = ```yaml
name: Qwen/Qwen3-8B
dtype: bfloat16
attn_implementation: sdpa
trust_remote_code: true
```
- `tokenizer` = ```yaml
padding_side_train: right
padding_side_infer: left
max_seq_length: 2048
pad_token: <|endoftext|>
```
- `masking` = ```yaml
response_only: true
```
- `data` = ```yaml
val_fraction: 0.05
drop_overlong: true
split_seed: 1234
schema_jitter_probability: 0.5
```
- `toolace` = ```yaml
hf_dataset: Team-ACE/ToolACE
raw_cache: ./data/toolace/raw/toolace.jsonl
enabled: false
```
- `xlam` = ```yaml
hf_dataset: Salesforce/xlam-function-calling-60k
raw_cache: ./data/xlam/raw/xlam-function-calling-60k.jsonl
enabled: false
```

---

### `blend_recipe.yaml`

Purpose: Dataset mixing recipe used before preprocessing.
Inherits from: none

Direct settings:

- `seed` = `42`
- `clear_output_dir` = `true`
- `output_file` = `./data/train/raw/blended.jsonl`
- `datasets` = ```yaml
- name: xLAM (Base FC)
  path: ./data/xlam/raw/xlam-function-calling-60k.jsonl
  weight: 0.6
- name: ToolACE (Intelligent)
  path: ./data/toolace/raw/toolace.jsonl
  weight: 0.4
  strategy: diversity
```

Interpretation: the dataset blender creates `blended.jsonl` from xLAM and ToolACE using 60/40 weighting and a diversity strategy for ToolACE.

---

### `train_common.yaml`

Purpose: Shared LoRA training defaults for BF16 and QLoRA.
Inherits from: `base.yaml`

Direct overrides:

- `quantization.mode` = `none`
- `lora.r` = `16`
- `lora.alpha` = `32`
- `lora.dropout` = `0.05`
- `lora.bias` = `none`
- `lora.target_modules` = `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- `lora.task_type` = `CAUSAL_LM`
- `train.num_train_epochs` = `3`
- `train.lr_scheduler_type` = `cosine`
- `train.warmup_ratio` = `0.03`
- `train.weight_decay` = `0.0`
- `train.bf16` = `true`
- `train.fp16` = `false`
- `train.gradient_checkpointing` = `true`
- `train.logging_steps` = `10`
- `train.report_to` = `none`
- `train.seed` = `42`
- `train.dataloader_num_workers` = `2`
- `train.overfit_single_batch` = `false`
- `train.eval_strategy` = `steps`
- `train.eval_steps` = `100`
- `train.save_strategy` = `steps`
- `train.save_steps` = `200`
- `train.save_total_limit` = `3`
- `train.load_best_model_at_end` = `false`
- `train.metric_for_best_model` = `eval_loss`
- `train.greater_is_better` = `false`
- `tracking.use_wandb` = `false`
- `tracking.project` = `toolcall_lm`
- `tracking.tags` = ``

---

### `train_lora.yaml`

Purpose: BF16 LoRA baseline training recipe.
Inherits from: `train_common.yaml`

Direct overrides:

- `run_name` = `lora_baseline`
- `output_subdir` = `lora_baseline`
- `train.per_device_train_batch_size` = `2`
- `train.per_device_eval_batch_size` = `2`
- `train.gradient_accumulation_steps` = `8`
- `train.learning_rate` = `0.0002`
- `train.optim` = `adamw_torch`
- `train.max_grad_norm` = `1.0`
- `train.load_best_model_at_end` = `true`
- `tracking.tags` = `lora, bf16, qwen3-8b`

Interpretation: BF16 full-precision base model with LoRA adapters, tuned for the Qwen3-8B backbone.
The effective batch size is 16 from batch size 2 × gradient accumulation 8.

---

### `train_qlora.yaml`

Purpose: QLoRA 4-bit training recipe.
Inherits from: `train_common.yaml`

Direct overrides:

- `run_name` = `qlora_baseline`
- `output_subdir` = `qlora_baseline`
- `quantization.mode` = `nf4`
- `quantization.double_quant` = `true`
- `quantization.compute_dtype` = `bfloat16`
- `quantization.quant_storage` = `uint8`
- `train.per_device_train_batch_size` = `4`
- `train.per_device_eval_batch_size` = `4`
- `train.gradient_accumulation_steps` = `4`
- `train.learning_rate` = `0.0002`
- `train.optim` = `paged_adamw_8bit`
- `train.max_grad_norm` = `0.3`
- `tracking.tags` = `qlora, nf4, qwen3-8b`

Interpretation: 4-bit NF4 QLoRA path for lower VRAM usage.
The effective batch size is 16 from batch size 4 × gradient accumulation 4.

---

### `train_lora_bf16.yaml`

Purpose: Named alias for the BF16 LoRA baseline.
Inherits from: `train_lora.yaml`

Direct overrides:

- `run_name` = `lora_bf16_baseline`
- `output_subdir` = `lora_bf16_baseline`

---

### `train_phase1.yaml`

Purpose: First phase xLAM + ToolACE training run.
Inherits from: `train_lora.yaml`

Direct overrides:

- `run_name` = `phase1_xlam_toolace_tier1`
- `output_subdir` = `phase1_xlam_toolace_tier1`
- `train.num_train_epochs` = `1`
- `train.learning_rate` = `0.0001`
- `train.warmup_ratio` = `0.05`
- `train.eval_steps` = `50`
- `train.save_steps` = `100`
- `train.save_total_limit` = `5`
- `train.load_best_model_at_end` = `false`

Interpretation: this is a one-epoch phase run with a smaller learning rate and slightly shorter warmup than the common baseline.

---

### `train_xlam_exp1.yaml`

Purpose: Controlled xLAM-only experiment.
Inherits from: `train_lora.yaml`

Direct overrides:

- `run_name` = `xlam_exp1`
- `output_subdir` = `xlam_exp1`
- `train.num_train_epochs` = `1`
- `train.max_steps` = `800`
- `train.eval_steps` = `200`
- `train.save_total_limit` = `4`
- `tracking.tags` = `xlam-only, exp1, qwen3-8b, controlled`

Interpretation: this is the controlled xLAM-only run, capped at 800 steps for a first signal rather than full convergence.

---

### `train_blended_exp2.yaml`

Purpose: Blended xLAM + ToolACE experiment with schema dropout.
Inherits from: `train_lora_bf16.yaml`

Direct overrides:

- `run_name` = `blended_xlam_toolace_exp2`
- `output_subdir` = `blended_exp2`
- `data.train_file` = `data/train/processed/blended.jsonl`
- `data.schema_dropout_prob` = `0.15`
- `train.num_train_epochs` = `1`
- `train.eval_steps` = `500`
- `train.save_steps` = `500`
- `train.save_total_limit` = `4`
- `tracking.tags` = `blended, xlam+toolace, exp2, qwen3-8b, schema-dropout`

Interpretation: this is the blended-training run that uses a prebuilt xLAM + ToolACE mix and adds schema dropout to reduce memorization of one schema style.

---

### `train_dry_run.yaml`

Purpose: Small BF16 dry run for pipeline checks.
Inherits from: `train_lora.yaml`

Direct overrides:

- `run_name` = `dry_run`
- `output_subdir` = `dry_run`
- `data.val_fraction` = `0.1`
- `data.max_train_examples` = `64`
- `data.max_val_examples` = `16`
- `train.num_train_epochs` = `1`
- `train.per_device_train_batch_size` = `1`
- `train.gradient_accumulation_steps` = `1`
- `train.max_steps` = `10`
- `train.logging_steps` = `1`
- `train.eval_strategy` = `no`
- `train.save_strategy` = `no`
- `train.warmup_ratio` = `0.0`
- `train.load_best_model_at_end` = `false`
- `train.gradient_checkpointing` = `false`

Interpretation: tiny BF16 smoke test. It is meant to prove the pipeline works, not to produce a meaningful model.

---

### `train_lora_dry_run.yaml`

Purpose: Tiny BF16 LoRA dry run.
Inherits from: `train_lora.yaml`

Direct overrides:

- `run_name` = `lora_dry_run`
- `output_subdir` = `lora_dry_run`
- `data.max_train_examples` = `32`
- `data.max_val_examples` = `8`
- `data.val_fraction` = `0.1`
- `train.max_steps` = `10`
- `train.per_device_train_batch_size` = `1`
- `train.per_device_eval_batch_size` = `1`
- `train.gradient_accumulation_steps` = `1`
- `train.gradient_checkpointing` = `false`
- `train.load_best_model_at_end` = `false`
- `train.save_strategy` = `no`
- `train.eval_strategy` = `no`
- `train.logging_steps` = `1`
- `train.warmup_ratio` = `0.0`

Interpretation: tiny BF16 LoRA smoke test with a very small example cap.

---

### `train_qlora_dry_run.yaml`

Purpose: Tiny QLoRA dry run.
Inherits from: `train_qlora.yaml`

Direct overrides:

- `run_name` = `qlora_dry_run`
- `output_subdir` = `qlora_dry_run`
- `data.max_train_examples` = `32`
- `data.max_val_examples` = `8`
- `data.val_fraction` = `0.1`
- `train.max_steps` = `10`
- `train.per_device_train_batch_size` = `1`
- `train.per_device_eval_batch_size` = `1`
- `train.gradient_accumulation_steps` = `1`
- `train.save_strategy` = `no`
- `train.eval_strategy` = `no`
- `train.logging_steps` = `1`
- `train.warmup_ratio` = `0.0`

Interpretation: tiny QLoRA smoke test that keeps the quantization path intact.

---

### `sanity_gpu.yaml`

Purpose: Very small GPU sanity check run.
Inherits from: `train_dry_run.yaml`

Direct overrides:

- `run_name` = `sanity_gpu`
- `output_subdir` = `sanity_gpu`
- `data.val_fraction` = `0.05`
- `data.max_train_examples` = `200`
- `data.max_val_examples` = `20`
- `train.max_steps` = `100`
- `train.logging_steps` = `10`

Interpretation: 100-step GPU sanity check to verify gradient flow, LoRA injection, and basic loss movement.

---

### `eval_bfcl.yaml`

Purpose: BFCL evaluation baseline.
Inherits from: `base.yaml`

Direct overrides:

- `eval.bfcl_model_name` = `Qwen/Qwen3-8B`
- `eval.local_model_path` = `outputs/blended_exp2_merged`
- `eval.backend` = `local`
- `eval.categories` = `simple_python, parallel, multiple, parallel_multiple, irrelevance, live_relevance, live_simple, live_multiple, multi_turn_base, multi_turn_miss_func, multi_turn_miss_param, multi_turn_long_context`
- `eval.temperature` = `0`
- `eval.max_tokens` = `512`
- `eval.api_base` = `http://127.0.0.1:8000/v1`
- `eval.api_key` = `dummy`
- `eval.adapter_path` = `null`
- `eval.results_subdir` = `bfcl_results_fintuned_XLAMToolAce_all`
- `eval.metrics_subdir` = `bfcl_metrics_fintuned_XLAMToolAce_all`
- `eval.gpu_memory_utilization` = `0.6`
- `eval.run_failure_analysis` = `false`

Interpretation: baseline BFCL evaluation setup. The `backend` can run locally, and the category list selects which benchmark subsets to execute.

---

### `eval_xlam_exp1.yaml`

Purpose: BFCL eval for xLAM-only experiment.
Inherits from: `eval_bfcl.yaml`

Direct overrides:

- `eval.adapter_path` = `outputs/checkpoints/xlam_exp1/final`
- `eval.categories` = `simple_python, parallel, multiple, parallel_multiple, irrelevance, live_relevance, live_simple, live_multiple`
- `eval.results_subdir` = `bfcl_results_xlam_exp1`
- `eval.metrics_subdir` = `bfcl_metrics_xlam_exp1`
- `eval.gpu_memory_utilization` = `0.9`
- `eval.run_failure_analysis` = `true`

Interpretation: evaluation for the xLAM-only checkpoint. It narrows the categories and enables failure analysis.

---

### `eval_blended_exp2.yaml`

Purpose: BFCL eval for blended experiment.
Inherits from: `eval_bfcl.yaml`

Direct overrides:

- `eval.local_model_path` = `/home/team-a/Desktop/qwen3`
- `eval.adapter_path` = `outputs/blended_exp2/final`
- `eval.results_subdir` = `bfcl_results_blended_exp2`
- `eval.metrics_subdir` = `bfcl_metrics_blended_exp2`

Interpretation: evaluation for the blended experiment checkpoint.

---

### `inference.yaml`

Purpose: Inference settings for CLI and API.
Inherits from: `base.yaml`

Direct overrides:

- `inference.adapter_path` = `outputs/checkpoints/xlam_exp1/final`
- `inference.max_new_tokens` = `512`
- `inference.do_sample` = `false`
- `inference.temperature` = `0.0`
- `inference.top_p` = `1.0`
- `inference.repetition_penalty` = `1.0`
- `inference.stop_strings` = ``
- `inference.validate_tool_call` = `true`
- `inference.merge_adapter` = `false`
- `inference.use_constrained_decoding` = `false`
- `api.host` = `127.0.0.1`
- `api.port` = `8000`
- `api.cors_origins` = ``
- `api.enable_streaming` = `true`

Interpretation: shared inference settings for both CLI and API serving.

---

### `inference_xlam_exp1.yaml`

Purpose: Inference settings for xLAM exp1 adapter.
Inherits from: `inference.yaml`

Direct overrides:


Interpretation: xLAM exp1 adapter plugged into the shared inference settings.

---

## Parameter glossary

### Global / path / model

| Parameter | Meaning |
|---|---|
| `seed` | Global seed for reproducibility. |
| `paths.*` | Shared filesystem locations used by preprocessing, training, logging, and checkpointing. |
| `model.name` | Base Hugging Face model identifier. |
| `model.dtype` | Precision for non-quantized model loading. |
| `model.attn_implementation` | Attention backend selection. |
| `model.trust_remote_code` | Allows custom model code from the model repo. |
| `tokenizer.padding_side_train` | Padding side while building training batches. |
| `tokenizer.padding_side_infer` | Padding side while generating. |
| `tokenizer.max_seq_length` | Maximum token length accepted during preprocessing. |
| `tokenizer.pad_token` | Padding token string used without changing vocab size. |
| `masking.response_only` | If true, loss is computed only on assistant response spans. |
| `data.val_fraction` | Fraction of processed data reserved for validation. |
| `data.drop_overlong` | Drop examples that exceed max sequence length. |
| `data.split_seed` | Seed for train/validation split. |
| `data.schema_jitter_probability` | Probability of alternating schema format during preprocessing. |
| `data.train_file` | Explicit path to a processed training JSONL file. |
| `data.schema_dropout_prob` | Drop or mask schema-specific information to reduce overfitting to one schema style. |
| `data.max_train_examples` | Cap the number of training examples for debug runs. |
| `data.max_val_examples` | Cap the number of validation examples for debug runs. |
| `toolace.hf_dataset` | Source dataset identifier for ToolACE. |
| `toolace.raw_cache` | ToolACE download cache path. |
| `toolace.enabled` | Documentation-only enable flag. |
| `xlam.hf_dataset` | Source dataset identifier for xLAM. |
| `xlam.raw_cache` | xLAM download cache path. |
| `xlam.enabled` | Documentation-only enable flag. |

### LoRA and quantization

| Parameter | Meaning |
|---|---|
| `quantization.mode` | Quantization mode for the base model, such as `none` or `nf4`. |
| `quantization.double_quant` | Whether to quantize quantization constants as well. |
| `quantization.compute_dtype` | Compute dtype used with quantized weights. |
| `quantization.quant_storage` | Storage dtype used for quantized tensors. |
| `lora.r` | LoRA rank. |
| `lora.alpha` | LoRA scaling factor. |
| `lora.dropout` | Adapter dropout rate. |
| `lora.bias` | Whether bias terms are trained. |
| `lora.target_modules` | Modules that receive LoRA adapters. |
| `lora.task_type` | PEFT task type. |

### Training

| Parameter | Meaning |
|---|---|
| `train.num_train_epochs` | Number of epochs to train for. |
| `train.max_steps` | Hard cap on optimizer steps. |
| `train.per_device_train_batch_size` | Training batch size per device. |
| `train.per_device_eval_batch_size` | Evaluation batch size per device. |
| `train.gradient_accumulation_steps` | Number of steps to accumulate gradients before one optimizer update. |
| `train.learning_rate` | Base learning rate. |
| `train.lr_scheduler_type` | Learning-rate scheduler. |
| `train.warmup_ratio` | Warmup portion of training. |
| `train.weight_decay` | Weight decay. |
| `train.optim` | Optimizer choice. |
| `train.bf16` | Enable BF16 computation. |
| `train.fp16` | Enable FP16 computation. |
| `train.gradient_checkpointing` | Reduce memory by recomputing activations. |
| `train.max_grad_norm` | Gradient clipping threshold. |
| `train.logging_steps` | Logging cadence. |
| `train.eval_strategy` | Evaluation cadence. |
| `train.eval_steps` | Evaluation interval. |
| `train.save_strategy` | Checkpoint save cadence. |
| `train.save_steps` | Checkpoint save interval. |
| `train.save_total_limit` | Maximum number of saved checkpoints. |
| `train.load_best_model_at_end` | Reload best checkpoint at the end. |
| `train.metric_for_best_model` | Metric used to pick the best checkpoint. |
| `train.greater_is_better` | Whether higher metric values are better. |
| `train.report_to` | Tracking backends to report to. |
| `train.seed` | Training seed. |
| `train.dataloader_num_workers` | DataLoader worker processes. |
| `train.overfit_single_batch` | Debug mode that focuses on one batch. |

### Tracking / run metadata

| Parameter | Meaning |
|---|---|
| `run_name` | Human-readable experiment name. |
| `output_subdir` | Subdirectory under the output root. |
| `tracking.use_wandb` | Whether to use Weights & Biases. |
| `tracking.project` | W&B project name. |
| `tracking.tags` | Run labels for filtering and comparison. |

### Evaluation

| Parameter | Meaning |
|---|---|
| `eval.bfcl_model_name` | Model name passed to BFCL. |
| `eval.local_model_path` | Path to the local model or merged checkpoint. |
| `eval.backend` | Evaluation backend, such as local or openai-style serving. |
| `eval.categories` | Benchmark subsets to run. |
| `eval.temperature` | Generation temperature. |
| `eval.max_tokens` | Maximum generation length for evaluation. |
| `eval.api_base` | Base URL for API-style evaluation. |
| `eval.api_key` | API key placeholder or token. |
| `eval.adapter_path` | Adapter checkpoint to load. |
| `eval.results_subdir` | Results output directory name. |
| `eval.metrics_subdir` | Metrics output directory name. |
| `eval.gpu_memory_utilization` | Memory budget for the local inference backend. |
| `eval.run_failure_analysis` | Whether to run post-evaluation failure analysis. |

### Inference / API

| Parameter | Meaning |
|---|---|
| `inference.adapter_path` | Adapter checkpoint to load for inference. |
| `inference.max_new_tokens` | Maximum number of new tokens to generate. |
| `inference.do_sample` | Enable stochastic sampling. |
| `inference.temperature` | Sampling temperature. |
| `inference.top_p` | Nucleus sampling cutoff. |
| `inference.repetition_penalty` | Penalty applied to repeated tokens. |
| `inference.stop_strings` | Strings that stop generation when emitted. |
| `inference.validate_tool_call` | Validate tool-call JSON against schema. |
| `inference.merge_adapter` | Merge LoRA adapter into base weights at load time. |
| `inference.use_constrained_decoding` | Use constrained decoding to force valid tool-call JSON. |
| `api.host` | API server host. |
| `api.port` | API server port. |
| `api.cors_origins` | Allowed CORS origins. |
| `api.enable_streaming` | Enable streaming responses. |

### Dataset blending

| Parameter | Meaning |
|---|---|
| `seed` | Seed for dataset sampling. |
| `clear_output_dir` | Delete old output files before writing the blended dataset. |
| `output_file` | Final blended JSONL file path. |
| `datasets[].name` | Human-readable dataset name. |
| `datasets[].path` | Path to the source JSONL. |
| `datasets[].weight` | Sampling weight used in the mix. |
| `datasets[].strategy` | Optional sampling strategy for that dataset. |

## Practical reading of these configs

- Use `train_common.yaml` when you want the shared LoRA defaults and a single place to change scheduler, LoRA rank, or logging behavior.
- Use `train_lora.yaml` when you want the BF16 full-precision training path.
- Use `train_qlora.yaml` when VRAM is tighter and you need a 4-bit base model.
- Use `train_xlam_exp1.yaml` for the controlled xLAM-only run.
- Use `train_blended_exp2.yaml` for the more advanced blended-data run with schema dropout.
- Use `train_*_dry_run.yaml` and `sanity_gpu.yaml` for smoke tests before a real training run.
- Use `eval_*` configs to keep benchmark evaluation separate from training.
- Use `inference.yaml` as the shared serving config, then override only the adapter path per experiment.
