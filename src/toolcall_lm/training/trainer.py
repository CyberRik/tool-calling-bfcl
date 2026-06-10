"""SFT training entry point with explicit assistant-only labels.

`run_training(cfg)` ties everything together:

  1. Set the seed.
  2. Load tokenizer (dedicated pad token + training chat template).
  3. Pretokenize datasets with explicit assistant-only labels.
  4. Load base model, resize embeddings, attach LoRA (incl. embed/lm_head if needed).
  5. Configure TRL's SFTTrainer on pretokenized `input_ids` + `labels`.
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
import traceback as _traceback_mod
from pathlib import Path
from typing import Optional

import torch
torch.set_float32_matmul_precision("high") 
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer

from ..data.dataset import build_datasets
from ..utils.config import DotDict, resolve_path
from ..utils.logging import get_logger, setup_logging
from ..utils.notifier import TrainingNotifier
from ..utils.seed import set_seed
from ..utils.status_store import StatusStore
from ..utils.te_patch import apply_te_checkpoint_patch
from .callbacks import CleanLogCallback, OverfitSanityCallback, StatusCallback
from .lora_config import build_bnb_config, build_lora_config
from .tokenizer_setup import (
    extra_lora_modules_to_save,
    load_training_tokenizer,
    resize_model_embeddings,
)

log = get_logger(__name__)


def run_training(cfg: DotDict, resume: str = "auto") -> Path:
    """Run SFT and return the directory holding the saved adapter.

    Args:
        cfg: Merged config DotDict.
        resume: Checkpoint resume mode.
            "auto" / "latest" — resume from the highest-numbered checkpoint-N
              dir in output_root if one exists and has trainer_state.json.
            "none" — always start from scratch.
            "<path>" — resume from that specific directory.
    """
    paths = cfg.paths
    output_root = resolve_path(paths.checkpoints) / cfg.output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=output_root / "training.log")
    set_seed(cfg.seed)
    _persist_resolved_config(cfg, output_root)
    _log_training_mode(cfg)

    notifier = _build_notifier(cfg)
    resume_checkpoint = _resolve_resume_checkpoint(resume, output_root)

    masking_cfg = cfg.get("masking", DotDict({}))
    use_response_only = masking_cfg.get("response_only", True)

    # ---- Tokenizer ----
    log.info("Loading tokenizer for %s", cfg.model.name)
    if use_response_only:
        tokenizer = load_training_tokenizer(
            cfg.model.name,
            trust_remote_code=cfg.model.trust_remote_code,
            padding_side=cfg.tokenizer.padding_side_train,
            pad_token=cfg.tokenizer.get("pad_token", "<|endoftext|>"),
            use_training_template=True,
        )
        training_template = tokenizer.chat_template
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model.name,
            trust_remote_code=cfg.model.trust_remote_code,
        )
        tokenizer.padding_side = cfg.tokenizer.padding_side_train
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.pad_token is None else tokenizer.pad_token
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        training_template = None

    # ---- Datasets (pretokenized) ----
    # data.train_file in the config takes precedence over the conventional
    # paths.train_processed/train.jsonl default. This lets per-experiment
    # configs point at any prepared JSONL without renaming files or creating
    # extra directories.
    train_file_override = cfg.data.get("train_file")
    if train_file_override:
        processed_file = resolve_path(train_file_override)
        log.info("Using explicit data.train_file: %s", processed_file)
    else:
        processed_file = resolve_path(paths.train_processed) / "train.jsonl"
    if not processed_file.exists():
        raise FileNotFoundError(
            f"Processed training file not found at {processed_file}.\n"
            "If data.train_file is set in your config, verify that path.\n"
            "Otherwise run `python scripts/preprocess_data.py`."
        )

    dataset_kwargs = {
        "processed_path": processed_file,
        "tokenizer": tokenizer,
        "max_seq_length": cfg.tokenizer.max_seq_length,
        "chat_template": training_template,
        "response_only": use_response_only,
    }
    
    # Dynamically map cfg.data arguments
    import inspect
    from ..data.dataset import build_datasets
    valid_dataset_keys = set(inspect.signature(build_datasets).parameters.keys())
    
    for k, v in cfg.data.items():
        if k in valid_dataset_keys and k not in dataset_kwargs:
            dataset_kwargs[k] = v
            
    train_ds, val_ds = build_datasets(**dataset_kwargs)

    _log_phase1_dataset_stats(processed_file, train_ds, val_ds)

    if cfg.train.overfit_single_batch:
        train_ds = train_ds.select(range(1))
        val_ds = val_ds.select(range(min(1, len(val_ds))))
        log.warning(
            "OVERFIT MODE: training on 1 example repeatedly to verify "
            "masking, tokenization, and continuation supervision"
        )
        _log_overfit_example_stats(train_ds, processed_file)

    # ---- Model ----
    bnb_config = build_bnb_config(cfg.quantization)
    dtype = getattr(torch, cfg.model.dtype) if bnb_config is None else None

    log.info("Loading base model: %s", cfg.model.name)

    # ------------------------------------------------------------------
    # FA4 monkeypatch — must run before from_pretrained() so that the
    # three HF registries are populated before PreTrainedModel.__init__
    # validates attn_implementation and calls lazy_import_flash_attention.
    #
    # Opt-in: only activated when the YAML model section contains
    #   attn_implementation: flash_attention_4
    # Any other value (sdpa, flash_attention_2, etc.) is passed through
    # to from_pretrained unchanged and this block is a no-op.
    # ------------------------------------------------------------------
    _requested_attn_impl = cfg.model.get("attn_implementation", "")
    if _requested_attn_impl == "flash_attention_4":
        from ..utils.fa4_patch import apply_fa4_monkeypatch
        apply_fa4_monkeypatch()
        log.info(
            "FA4 monkeypatch applied — loading model with "
            "attn_implementation='flash_attention_4'"
        )

    import inspect
    valid_model_keys = set(inspect.signature(AutoModelForCausalLM.from_pretrained).parameters.keys())
    # from_pretrained kwargs accept **kwargs that are passed to config or model
    # So we don't strictly filter them by signature. However, to be safe we pass explicitly
    # and then unpack remaining cfg.model keys as kwargs.
    model_kwargs = {
        "pretrained_model_name_or_path": cfg.model.name,
        "quantization_config": bnb_config,
        "torch_dtype": dtype,
        "device_map": {"": 0},
    }

    # Pre-defined keys that are handled explicitly above or shouldn't be passed blindly
    handled_model_keys = {"name", "dtype"}

    for k, v in cfg.model.items():
        if k not in handled_model_keys:
            model_kwargs[k] = v

    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)

    if use_response_only:
        resize_model_embeddings(model, tokenizer)

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.train.gradient_checkpointing
        )
    if cfg.train.gradient_checkpointing:
        # FP8 + gradient checkpointing requires TE's own checkpoint so that
        # te.Linear layers save the correct intermediate tensors for FP8 state.
        # Only patch when GC is actually on; otherwise standard torch checkpoint
        # is untouched and BF16 runs are unaffected. (No-op if TE not installed.)
        apply_te_checkpoint_patch()
        model.enable_input_require_grads()

    # ---- LoRA ----
    lora_cfg = dict(cfg.lora)
    extra_modules = extra_lora_modules_to_save(tokenizer)
    if extra_modules and not lora_cfg.get("modules_to_save"):
        lora_cfg["modules_to_save"] = extra_modules
        log.info("LoRA modules_to_save extended for new pad token: %s", extra_modules)

    lora_config = build_lora_config(lora_cfg, quant_cfg=dict(cfg.quantization))
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    _log_trainable_params(model)

    # ---- TRL SFTConfig ----
    # In overfit mode, cap max_steps at 20 so the loop terminates automatically.
    max_steps = cfg.train.get("max_steps", -1)
    if cfg.train.overfit_single_batch and max_steps <= 0:
        max_steps = 20
        log.info("OVERFIT MODE: capping max_steps=20 (override with train.max_steps)")

    import inspect
    valid_sft_keys = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    
    sft_kwargs = {
        "output_dir": str(output_root),
        "run_name": cfg.get("run_name"),
        "max_steps": max_steps,
        "max_length": cfg.tokenizer.max_seq_length,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "completion_only_loss": False,
        "assistant_only_loss": False,
        "packing": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
    }
    
    # Dynamically inject all remaining valid HF kwargs from cfg.train
    for k, v in cfg.train.items():
        # Handle custom keys that shouldn't go to HF
        if k in ["overfit_single_batch"]:
            continue
            
        # Legacy mapping for transformers >= 5.x
        if k == "group_by_length":
            if v and "train_sampling_strategy" not in sft_kwargs:
                sft_kwargs["train_sampling_strategy"] = "group_by_length"
            continue
            
        if k in valid_sft_keys:
            # Special case for lists (like report_to)
            if k == "report_to" and isinstance(v, list):
                sft_kwargs[k] = list(v)
            else:
                sft_kwargs[k] = v
        else:
            log.warning(f"YAML config train.{k} is not a valid SFTConfig parameter; ignoring.")

    sft_config = SFTConfig(**sft_kwargs)

    # DataCollatorForSeq2Seq pads input_ids with pad_token_id and pads labels
    # with -100, so padding positions never contribute to the loss. This is
    # required when the dataset carries pre-built labels (skip_prepare_dataset).
    # pad_to_multiple_of=16: Transformer Engine's FP8 GEMM requires the leading
    # dimension to be a multiple of 16. In backward, the wgrad GEMM contracts
    # over the token dimension, so the padded batch length must be divisible by
    # 16 or TE aborts ("ret.lda % 16 == 0 ... Caller must pad"). 16 is also a
    # multiple of 8, so BF16/QLoRA runs are unaffected (a few extra masked pads).
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=16,
        label_pad_token_id=-100,
        padding=True,
    )

    callbacks = [CleanLogCallback()]
    if cfg.train.overfit_single_batch:
        callbacks.append(OverfitSanityCallback())

    # ---- Watchdog ----
    watchdog = _build_watchdog(cfg, notifier)
    if watchdog is not None:
        callbacks.append(watchdog.callback)

    # ---- Status store + callback ----
    # The Telegram bot (scripts/status_bot.py) reads this file independently.
    status_store = _build_status_store(cfg)
    status_cb = _build_status_callback(
        cfg, status_store, notifier,
        watchdog_active=(watchdog is not None),
    )
    callbacks.append(status_cb)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    if watchdog is not None:
        watchdog.start()

    try:
        notifier.send_start(checkpoint=resume_checkpoint)
        log.info("Starting training (response_only=%s)", use_response_only)
        trainer.train(resume_from_checkpoint=resume_checkpoint)
        log.info("Training complete")
    except Exception as exc:
        tb_str = _traceback_mod.format_exc()
        status_cb.mark_failed()
        notifier.send_failure(reason=str(exc), traceback_str=tb_str)
        raise
    finally:
        if watchdog is not None:
            watchdog.stop()

    final_dir = output_root / "final"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    log.info("Saved final adapter to %s", final_dir)

    notifier.send_complete(str(final_dir))
    return final_dir


def _log_phase1_dataset_stats(processed_file: Path, train_ds, val_ds) -> None:
    """Log Phase 1 dataset composition at startup (xLAM / ToolACE counts, ESD)."""
    xlam_count = 0
    toolace_count = 0
    esd_vals: list[float] = []

    with open(processed_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            src = row.get("source_dataset", "unknown")
            if src == "xlam":
                xlam_count += 1
            elif src == "toolace":
                toolace_count += 1
                tus = float(row.get("trajectory_utility_score") or 0.0)
                # Approximate ESD from TUS (actual ESD tracked by build_phase1_dataset)
                esd_vals.append(tus)

    median_esd = sorted(esd_vals)[len(esd_vals) // 2] if esd_vals else 0.0
    log.info("=" * 60)
    log.info("PHASE 1 STARTUP — DATASET COMPOSITION")
    log.info("  xLAM rows             : %d", xlam_count)
    log.info("  ToolACE rows          : %d", toolace_count)
    log.info("  Train examples        : %d", len(train_ds))
    log.info("  Val examples          : %d", len(val_ds))
    if toolace_count > 0:
        log.info("  ToolACE TUS (proxy ESD) median : %.3f", median_esd)
    if toolace_count == 0:
        log.warning("STARTUP — No ToolACE rows in Phase 1 JSONL. "
                    "Build the dataset with build_phase1_dataset.py first.")
    log.info("=" * 60)


def _log_trainable_params(model) -> None:
    """Log trainable parameter count and percentage."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / max(1, total)
    log.info("Trainable parameters: %d / %d (%.4f%%)", trainable, total, pct)
    if pct > 5.0:
        log.warning(
            "Trainable parameter fraction %.2f%% is unusually high for LoRA. "
            "Check that modules_to_save is not capturing too many layers.",
            pct,
        )


def _log_overfit_example_stats(train_ds, processed_file: Path) -> None:
    """Log properties of the single example used in overfit mode."""
    # Assistant fraction from the pre-built tokenized example
    labels = train_ds[0].get("labels", [])
    if labels:
        n_asst = sum(1 for lbl in labels if lbl != -100)
        asst_frac = n_asst / len(labels)
        log.info("OVERFIT EXAMPLE — total tokens: %d", len(labels))
        log.info("OVERFIT EXAMPLE — assistant tokens: %d  (%.1f%%)", n_asst, 100 * asst_frac)
        if asst_frac < 0.05:
            log.warning(
                "OVERFIT EXAMPLE — assistant fraction %.1f%% < 5%%. "
                "The example is almost all context; loss may not converge well.",
                100 * asst_frac,
            )

    # Reinjection cycles from the raw JSONL (first row = same example)
    try:
        with open(processed_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                messages = row.get("messages") or []
                cycles = sum(
                    1
                    for i, m in enumerate(messages)
                    if m.get("role") == "assistant"
                    and i > 0
                    and messages[i - 1].get("role") == "tool"
                )
                src = row.get("source_dataset", "unknown")
                subset = row.get("subset_type", "unknown")
                log.info(
                    "OVERFIT EXAMPLE — source=%s  subset_type=%s  reinjection_cycles=%d",
                    src, subset, cycles,
                )
                if cycles == 0:
                    log.warning(
                        "OVERFIT EXAMPLE — 0 reinjection cycles. "
                        "For ToolACE Phase 1, prefer an example with at least 1 cycle. "
                        "Re-order the Phase 1 JSONL to put ToolACE rows first, "
                        "or set data.max_train_examples to slice from a ToolACE row."
                    )
                break
    except Exception as exc:
        log.warning("OVERFIT EXAMPLE — could not read raw row properties: %s", exc)


def _log_training_mode(cfg: DotDict) -> None:
    """Emit a mode banner before model loading so it is the first thing in the log."""
    quant_cfg = cfg.get("quantization", DotDict({}))
    mode = quant_cfg.get("mode", "none")
    train_cfg = cfg.train

    if mode == "none":
        label = "LoRA (BF16)"
        compute_dtype = "bfloat16" if train_cfg.get("bf16", False) else "float16"
    elif mode == "nf4":
        label = "QLoRA (NF4)"
        compute_dtype = quant_cfg.get("compute_dtype", "bfloat16")
    elif mode == "int8":
        label = "QLoRA (INT8)"
        compute_dtype = "float16"
    else:
        label = f"Unknown ({mode})"
        compute_dtype = "unknown"

    log.info("=" * 60)
    log.info("TRAINING MODE : %s", label)
    log.info("  quantization  : %s", mode)
    log.info("  compute dtype : %s", compute_dtype)
    log.info("  optimizer     : %s", train_cfg.get("optim", "(default)"))
    log.info("  grad ckpt     : %s", train_cfg.get("gradient_checkpointing", False))
    log.info("  run name      : %s", cfg.get("run_name", "(unset)"))
    log.info("=" * 60)


def _list_checkpoints_sorted(output_root: Path) -> list[tuple[int, Path]]:
    """Return all checkpoint-N dirs in output_root, sorted ascending by step."""
    candidates: list[tuple[int, Path]] = []
    if not output_root.exists():
        return []
    for p in output_root.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                candidates.append((step, p))
            except (ValueError, IndexError):
                continue
    candidates.sort(key=lambda t: t[0])
    return candidates


def _is_valid_checkpoint(ckpt: Path) -> tuple[bool, str]:
    """Check whether a checkpoint directory is safe to resume from.

    Returns (is_valid, reason_string).  Three checks are required:

    1. trainer_state.json must exist, be valid JSON, and have global_step > 0.
       Missing or corrupt → HF Trainer raises a confusing error on resume.
    2. adapter_config.json must exist.
       Missing → PEFT cannot attach the adapter on resume.
    3. adapter_model.safetensors OR adapter_model.bin must exist.
       Missing → weights were never written (interrupted mid-save).
    """
    state_path = ckpt / "trainer_state.json"
    if not state_path.exists():
        return False, "missing trainer_state.json"

    try:
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
    except Exception as exc:
        return False, f"trainer_state.json unreadable: {exc}"

    global_step = state.get("global_step", 0)
    if global_step <= 0:
        return False, f"global_step={global_step!r} (not a real checkpoint)"

    if not (ckpt / "adapter_config.json").exists():
        return False, "missing adapter_config.json"

    has_weights = (ckpt / "adapter_model.safetensors").exists() or (
        ckpt / "adapter_model.bin"
    ).exists()
    if not has_weights:
        return False, "missing adapter_model weights"

    return True, f"step={global_step}"


def _resolve_resume_checkpoint(
    resume: str, output_root: Path
) -> Optional[str]:
    """Resolve --resume value to a path string for trainer.train(), or None.

    For 'auto'/'latest': scans output_root for checkpoint-N dirs, validates
    each (newest first), and selects the first valid one.  Falls back through
    corrupt checkpoints rather than starting fresh unnecessarily.

    Logs a table of all checkpoints with their validation results.
    """
    if resume in ("auto", "latest"):
        checkpoints = _list_checkpoints_sorted(output_root)  # ascending by step

        if not checkpoints:
            log.info("[Resume] No checkpoint directories found — starting fresh")
            return None

        # Validate all checkpoints (newest first) and collect results
        results: list[tuple[str, bool, str, bool]] = []  # (name, valid, reason, selected)
        selected: Optional[Path] = None

        for _step, ckpt in reversed(checkpoints):
            valid, reason = _is_valid_checkpoint(ckpt)
            is_selected = valid and selected is None
            if is_selected:
                selected = ckpt
            results.append((ckpt.name, valid, reason, is_selected))

        # Log the audit table (newest first = same order as results)
        log.info("[Resume] Checkpoint audit:")
        log.info("[Resume]   %-28s  %-6s  %-35s  %s", "Checkpoint", "Valid?", "Reason", "")
        log.info("[Resume]   %s", "-" * 80)
        for name, valid, reason, is_sel in results:
            tag = "<-- SELECTED" if is_sel else ""
            log.info(
                "[Resume]   %-28s  %-6s  %-35s  %s",
                name,
                "YES" if valid else "NO",
                reason,
                tag,
            )

        if selected is None:
            log.warning(
                "[Resume] No valid checkpoint among %d candidate(s) — starting fresh",
                len(checkpoints),
            )
            return None

        log.info("[Resume] Resuming from: %s", selected.name)
        return str(selected)

    if resume == "none":
        log.info("[Resume] Resume disabled — starting fresh")
        return None

    # Explicit path provided by the user
    ckpt = Path(resume)
    if not ckpt.exists():
        raise FileNotFoundError(f"[Resume] Specified checkpoint not found: {ckpt}")
    valid, reason = _is_valid_checkpoint(ckpt)
    if not valid:
        raise ValueError(
            f"[Resume] Specified checkpoint failed validation: {reason} ({ckpt})"
        )
    log.info("[Resume] Resuming from specified checkpoint: %s (%s)", ckpt, reason)
    return str(ckpt)


def _build_notifier(cfg: DotDict) -> TrainingNotifier:
    notif_cfg = cfg.get("notifications", DotDict({}))
    return TrainingNotifier(
        run_name=cfg.get("run_name", "unknown"),
        discord_webhook=notif_cfg.get("discord_webhook") or None,
        telegram_bot_token=notif_cfg.get("telegram_bot_token") or None,
        telegram_chat_id=str(notif_cfg.get("telegram_chat_id") or "") or None,
        generic_webhook=notif_cfg.get("generic_webhook") or None,
        enabled=bool(notif_cfg.get("enabled", False)),
    )


def _build_watchdog(cfg: DotDict, notifier: TrainingNotifier):
    """Return a TrainingWatchdog if enabled in config, else None."""
    wd_cfg = cfg.get("watchdog", DotDict({}))
    if not wd_cfg.get("enabled", False):
        return None
    from .watchdog import TrainingWatchdog
    grace_raw = wd_cfg.get("grace_period_seconds")
    return TrainingWatchdog(
        stall_timeout_minutes=float(wd_cfg.get("stall_timeout_minutes", 30)),
        fail_on_stall=bool(wd_cfg.get("fail_on_stall", False)),
        poll_interval_seconds=float(wd_cfg.get("poll_interval_seconds", 60)),
        grace_period_seconds=float(grace_raw) if grace_raw is not None else None,
        notifier=notifier,
    )


def _build_status_store(cfg: DotDict) -> StatusStore:
    runtime_dir = resolve_path(cfg.paths.get("runtime", "./runtime"))
    return StatusStore(runtime_dir / "status.json")


def _build_status_callback(
    cfg: DotDict,
    store: StatusStore,
    notifier: TrainingNotifier,
    watchdog_active: bool,
) -> StatusCallback:
    notif_cfg = cfg.get("notifications", DotDict({}))
    interval_h = float(notif_cfg.get("heartbeat_interval_hours", 24))
    heartbeat_on = bool(notif_cfg.get("daily_heartbeat", False))
    interval_s = interval_h * 3600.0 if heartbeat_on else 0.0
    return StatusCallback(
        store=store,
        notifier=notifier,
        run_name=cfg.get("run_name", "unknown"),
        watchdog_active=watchdog_active,
        notifications_enabled=bool(notif_cfg.get("enabled", False)),
        heartbeat_interval_s=interval_s,
    )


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