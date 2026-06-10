"""DPO (Direct Preference Optimization) training entry point — Stage-2 add-on.

`run_dpo_training(cfg)` aligns an already-SFT'd checkpoint against programmatic
preference pairs (see data/preference_builder.py). It is deliberately isolated
from the SFT path: nothing in trainer.py/dataset.py imports this module, and it
loads its own pre-rendered preference JSONL instead of build_datasets().

DGX-Spark memory note
---------------------
We start from the *merged* full SFT model and attach a FRESH LoRA adapter via
`peft_config`. TRL's DPOTrainer then uses the base model with the adapter
DISABLED as the implicit reference policy — so only ONE 16 GB model is resident
(no separate reference model). This is the key optimization for the 128 GB
unified-memory GB10.

Data format
-----------
Pre-rendered standard DPO triples (prompt/chosen/rejected strings). Because the
strings already contain the chat template + tool schemas + special tokens, TRL
does NOT re-apply a template, so prompt/completion boundaries match SFT exactly.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

torch.set_float32_matmul_precision("high")

from datasets import load_dataset
from transformers import AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

from ..utils.config import DotDict, resolve_path
from ..utils.logging import get_logger, setup_logging
from ..utils.seed import set_seed
from ..utils.te_patch import apply_te_checkpoint_patch
from .lora_config import build_bnb_config, build_lora_config
from .tokenizer_setup import load_training_tokenizer
from .trainer import _resolve_resume_checkpoint  # reuse SFT resume logic

log = get_logger(__name__)


def run_dpo_training(cfg: DotDict, resume: str = "auto") -> Path:
    """Run DPO and return the directory holding the saved adapter."""
    output_root = resolve_path(cfg.paths.checkpoints) / cfg.output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=output_root / "training.log")
    set_seed(cfg.seed)
    _persist_resolved_config(cfg, output_root)

    log.info("=" * 60)
    log.info("DPO TRAINING (Stage 2 — preference alignment)")
    log.info("  policy/reference base : %s", cfg.model.name)
    log.info("  run name              : %s", cfg.get("run_name", "(unset)"))
    log.info("=" * 60)

    resume_checkpoint = _resolve_resume_checkpoint(resume, output_root)

    # ---- Tokenizer (from the merged SFT checkpoint; keep its native template) ----
    tokenizer = load_training_tokenizer(
        cfg.model.name,
        trust_remote_code=cfg.model.get("trust_remote_code", True),
        padding_side=cfg.tokenizer.get("padding_side_train", "right"),
        pad_token=cfg.tokenizer.get("pad_token", "<|endoftext|>"),
        use_training_template=False,  # pairs are pre-rendered; no template needed
    )

    # ---- Preference datasets (pre-rendered prompt/chosen/rejected strings) ----
    train_file = resolve_path(cfg.data.preference_file)
    val_file = cfg.data.get("preference_val_file")
    if not train_file.exists():
        raise FileNotFoundError(
            f"Preference train file not found: {train_file}\n"
            "Run scripts/build_preference_data.py first."
        )
    data_files = {"train": str(train_file)}
    if val_file and resolve_path(val_file).exists():
        data_files["validation"] = str(resolve_path(val_file))

    ds = load_dataset("json", data_files=data_files)
    train_ds = ds["train"]
    val_ds = ds.get("validation")
    log.info("Loaded preference pairs: %d train / %s val",
             len(train_ds), len(val_ds) if val_ds is not None else 0)

    # ---- Base model = merged SFT checkpoint ----
    bnb_config = build_bnb_config(cfg.quantization)
    dtype = getattr(torch, cfg.model.dtype) if bnb_config is None else None
    log.info("Loading base model: %s", cfg.model.name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=bnb_config,
        torch_dtype=dtype,
        device_map={"": 0},
        trust_remote_code=cfg.model.get("trust_remote_code", True),
        attn_implementation=cfg.model.get("attn_implementation", "sdpa"),
    )
    if cfg.train.get("gradient_checkpointing", False):
        # FP8 + gradient checkpointing requires TE's own checkpoint so that
        # te.Linear layers save the correct intermediate tensors for FP8 state.
        # Only patch when GC is actually on; otherwise standard torch checkpoint
        # is untouched and BF16 runs are unaffected. (No-op if TE not installed.)
        apply_te_checkpoint_patch()
        model.enable_input_require_grads()

    # SDPA backend preference: the math fallback materializes the full L×L attention
    # matrix (~94x slower, ~31x more memory at L=4096 on sm_121). Prefer the flash /
    # mem-efficient kernels, which both work on this GPU. Mem-efficient supports the
    # padding masks that disqualify the flash kernel, so we keep math only as a last
    # resort to avoid a hard error on any unsupported shape.
    if cfg.model.get("attn_implementation", "sdpa") == "sdpa" and torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
        log.info("SDPA backends: flash=on mem_efficient=on math=off")

    # ---- Fresh LoRA adapter (DPOTrainer uses base+disabled-adapter as ref) ----
    lora_config = build_lora_config(dict(cfg.lora), quant_cfg=dict(cfg.quantization))

    # ---- DPOConfig: base defaults + dynamic injection of cfg.train ----
    valid_keys = set(inspect.signature(DPOConfig.__init__).parameters.keys())
    dpo_kwargs: dict = {
        "output_dir": str(output_root),
        "run_name": cfg.get("run_name"),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "remove_unused_columns": False,
    }
    for k, v in cfg.train.items():
        if k in ("overfit_single_batch", "group_by_length"):
            continue
        if k in valid_keys and k not in dpo_kwargs:
            dpo_kwargs[k] = list(v) if (k == "report_to" and isinstance(v, list)) else v
        elif k not in valid_keys:
            log.warning("train.%s is not a valid DPOConfig parameter; ignoring.", k)

    dpo_config = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,           # implicit reference via disabled PEFT adapter
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    log.info("Starting DPO training")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    log.info("DPO training complete")

    final_dir = output_root / "final"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    log.info("Saved DPO adapter to %s", final_dir)
    return final_dir


def _persist_resolved_config(cfg: DotDict, output_dir: Path) -> None:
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
