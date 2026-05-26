"""SFT training entry point.

`run_training(cfg)` ties everything together:

  1. Set the seed.
  2. Load tokenizer + base model (optionally quantized).
  3. Attach a LoRA adapter via PEFT.
  4. Build train + val datasets from the processed JSONL.
  5. Configure TRL's SFTTrainer.
  6. Train.
  7. Save the adapter + tokenizer.

Failure modes you'll actually hit:
  - Dataset path missing -> caught up front with a clear message.
  - OOM -> reduce per_device_train_batch_size, raise gradient_accumulation,
    enable QLoRA, or shrink max_seq_length.
  - bitsandbytes import error -> use train_lora_bf16.yaml (no quant).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from ..data.dataset import build_datasets
from ..utils.config import DotDict, resolve_path
from ..utils.logging import get_logger, setup_logging
from ..utils.seed import set_seed
from .callbacks import CleanLogCallback
from .lora_config import build_bnb_config, build_lora_config

log = get_logger(__name__)


def run_training(cfg: DotDict) -> Path:
    """Run SFT and return the directory holding the saved adapter."""
    paths = cfg.paths
    output_root = resolve_path(paths.checkpoints) / cfg.output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=output_root / "training.log")
    set_seed(cfg.seed)
    _persist_resolved_config(cfg, output_root)

    # ---- Tokenizer ----
    log.info("Loading tokenizer for %s", cfg.model.name)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=cfg.model.trust_remote_code
    )
    tokenizer.padding_side = cfg.tokenizer.padding_side_train
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Datasets ----
    processed_file = resolve_path(paths.train_processed) / "train.jsonl"
    if not processed_file.exists():
        raise FileNotFoundError(
            f"Processed training file not found at {processed_file}.\n"
            "Did you run `python scripts/preprocess_data.py`?"
        )

    train_ds, val_ds = build_datasets(
        processed_path=processed_file,
        tokenizer=tokenizer,
        max_seq_length=cfg.tokenizer.max_seq_length,
        val_fraction=cfg.data.val_fraction,
        split_seed=cfg.data.split_seed,
        drop_overlong=cfg.data.drop_overlong,
        max_train_examples=cfg.data.get("max_train_examples"),
        max_val_examples=cfg.data.get("max_val_examples"),
    )

    if cfg.train.overfit_single_batch:
        # Repeat the same single example over and over. Loss should fall to
        # near-zero within ~50 steps; if it doesn't, the loss is not
        # actually flowing into the adapter.
        train_ds = train_ds.select(range(1))
        val_ds = val_ds.select(range(min(1, len(val_ds))))
        log.warning("OVERFIT MODE: training on 1 example to verify the loop")

    # ---- Model ----
    bnb_config = build_bnb_config(cfg.quantization)
    dtype = getattr(torch, cfg.model.dtype) if bnb_config is None else None

    log.info("Loading base model: %s", cfg.model.name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=bnb_config,
        torch_dtype=dtype,
        attn_implementation=cfg.model.attn_implementation,
        device_map="auto",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    # Without this, gradient checkpointing + quant misbehaves.
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    if cfg.train.gradient_checkpointing:
        # Required so the inputs flowing into the checkpointed forward pass
        # don't get detached from autograd.
        model.enable_input_require_grads()

    # ---- LoRA ----
    lora_config = build_lora_config(cfg.lora)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- TRL SFTConfig ----
    sft_config = SFTConfig(
        output_dir=str(output_root),
        run_name=cfg.run_name,
        num_train_epochs=cfg.train.num_train_epochs,
        max_steps=cfg.train.get("max_steps", -1),
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        learning_rate=cfg.train.learning_rate,
        lr_scheduler_type=cfg.train.lr_scheduler_type,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.train.weight_decay,
        optim=cfg.train.optim,
        bf16=cfg.train.bf16,
        fp16=cfg.train.fp16,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        max_grad_norm=cfg.train.max_grad_norm,
        logging_steps=cfg.train.logging_steps,
        eval_strategy=cfg.train.eval_strategy,
        eval_steps=cfg.train.get("eval_steps"),
        save_strategy=cfg.train.save_strategy,
        save_steps=cfg.train.get("save_steps"),
        save_total_limit=cfg.train.save_total_limit,
        load_best_model_at_end=cfg.train.load_best_model_at_end,
        metric_for_best_model=cfg.train.metric_for_best_model,
        greater_is_better=cfg.train.greater_is_better,
        report_to=list(cfg.train.report_to),
        seed=cfg.train.seed,
        dataloader_num_workers=cfg.train.dataloader_num_workers,
        max_length=cfg.tokenizer.max_seq_length,
        dataset_text_field="text",
        packing=False,    # safer default; flip to True for big homogeneous datasets
    )

    # ---- Trainer ----
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        processing_class=tokenizer,
        callbacks=[CleanLogCallback()],
    )

    log.info("Starting training")
    trainer.train()
    log.info("Training complete")

    # ---- Save ----
    final_dir = output_root / "final"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    log.info("Saved final adapter to %s", final_dir)

    return final_dir


def _persist_resolved_config(cfg: DotDict, output_dir: Path) -> None:
    """Drop a copy of the resolved config alongside the checkpoint."""
    out = output_dir / "resolved_config.json"
    with open(out, "w") as f:
        json.dump(_to_plain_dict(cfg), f, indent=2)
    log.info("Wrote resolved config to %s", out)


def _to_plain_dict(d):
    if isinstance(d, dict):
        return {k: _to_plain_dict(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_to_plain_dict(v) for v in d]
    return d
