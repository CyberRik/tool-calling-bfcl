"""Unsloth NF4 QLoRA training entry for EXP5 (Qwen3-8B tool-calling).

This is the single production training path after the FP8/TE retirement
(decision: memory/project_exp5_unsloth_decision). It is intentionally
decoupled from the legacy `trainer.py` (which is TE/FA4-shaped) but reuses the
framework-agnostic reliability stack: notifier, watchdog, status store, and the
Clean/Overfit/Status callbacks.

Key choices (audited 2026-06-11):
  - Model loading = OPTION B: FastLanguageModel.from_pretrained("Qwen/Qwen3-8B",
    load_in_4bit=True) — standard NF4 on canonical base weights, NOT the
    pre-quantized unsloth/Qwen3-8B-unsloth-bnb-4bit (lower bnb-format coupling
    risk on sm_121; base ships pad=<|endoftext|> != eos, no resize needed).
  - Masking = train_on_responses_only(instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n"). PROVEN no tool-output leakage:
    Qwen3 folds role=="tool" into user turns (0/600 rows leak).
  - max_seq_length = 16384. Run the overlong pre-pass
    (scripts/prepare_exp5_blend.py) on the blend FIRST so Unsloth never blind-
    cuts; every row arrives <= max_seq_length.
  - enable_thinking=False on render is a documented no-op for training (kept
    explicit). Data is mixed (ToolMind 100% <think>, 30k base 0%).

NOTE: unsloth MUST be imported before transformers/trl so its patches apply.
Data augmentation (schema jitter/dropout/thought injection) is intentionally
OFF here for a clean baseline; port into `_render_text` once the baseline is
benchmarked.
"""

from __future__ import annotations

import json
import traceback as _traceback_mod
from pathlib import Path
from typing import Optional

# Unsloth first — patches transformers/trl on import.
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from ..utils.config import DotDict, resolve_path
from ..utils.env_sanitize import sanitize_process_env
from ..utils.logging import get_logger, setup_logging
from ..utils.notifier import TrainingNotifier
from ..utils.seed import set_seed
from ..utils.status_store import StatusStore
from .callbacks import CleanLogCallback, OverfitSanityCallback, StatusCallback

log = get_logger(__name__)

INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"
DEFAULT_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def run_training(cfg: DotDict, resume: str = "auto") -> Path:
    """Run Unsloth NF4 QLoRA SFT and return the directory with the saved adapter.

    Args mirror the legacy trainer so scripts/train.py can dispatch here:
        cfg:    merged config DotDict.
        resume: "auto"/"latest" (resume newest valid checkpoint), "none"
                (fresh), or an explicit checkpoint path.
    """
    paths = cfg.paths
    output_root = resolve_path(paths.checkpoints) / cfg.output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=output_root / "training.log")
    set_seed(cfg.seed)
    _persist_resolved_config(cfg, output_root)

    max_seq = int(cfg.tokenizer.max_seq_length)
    overfit = bool(cfg.train.get("overfit_single_batch", False))

    notifier = _build_notifier(cfg)
    resume_checkpoint = _resolve_resume_checkpoint(resume, output_root)

    # ---- Model + tokenizer (Option B: base Qwen3-8B, NF4 at load) ----
    log.info("Loading base model in NF4 (option B): %s", cfg.model.name)
    fp_kwargs = dict(
        model_name=cfg.model.name,
        max_seq_length=max_seq,
        dtype=None,                # auto -> bf16 on Blackwell
        load_in_4bit=True,
        full_finetuning=False,
        # Force the entire model onto GPU 0. Without this, Unsloth passes
        # device_map="auto" down to AutoModelForCausalLM.from_pretrained,
        # which calls infer_auto_device_map and may assign some modules to CPU
        # (common on GB10 where the CUDA context overhead causes a conservative
        # free-memory estimate). BNB NF4 quantizer then hard-fails with
        # "Some modules are dispatched on the CPU or the disk" even when 100+
        # GB of VRAM are available. Pinning to {"": 0} bypasses auto-inference
        # entirely and is the standard Unsloth single-GPU recommendation.
        device_map={"": 0},
    )
    # Attention backend. SDPA was only needed on the FP8/TE path; here FA2
    # (flash-attn 2.8.2, built for sm_121 in the production image) is preferred
    # for O(N) memory at seq 16384. Unsloth falls back to xformers/SDPA if FA2
    # is unavailable. Ignore the stale flash_attention_4 that base.yaml carries
    # (TE-only; Unsloth does not support it).
    attn_impl = cfg.model.get("attn_implementation")
    if attn_impl and attn_impl != "flash_attention_4":
        fp_kwargs["attn_implementation"] = attn_impl
        log.info("Requesting attn_implementation=%s", attn_impl)
    model, tokenizer = FastLanguageModel.from_pretrained(**fp_kwargs)
    log.info(
        "Tokenizer pad=%r(id=%s) eos=%r(id=%s) pad_aliases_eos=%s",
        tokenizer.pad_token, tokenizer.pad_token_id,
        tokenizer.eos_token, tokenizer.eos_token_id,
        tokenizer.pad_token_id == tokenizer.eos_token_id,
    )
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        log.warning(
            "pad token aliases eos — assistant EOS supervision may be masked. "
            "Base Qwen3-8B normally ships a distinct <|endoftext|> pad."
        )

    # ---- LoRA (matches train_common.yaml: r16/a32/drop0.05, 7 projections) ----
    lora = dict(cfg.lora)
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        bias=lora.get("bias", "none"),
        target_modules=list(lora.get("target_modules", DEFAULT_TARGET_MODULES)),
        # GC mode. "unsloth" = Unsloth's gradient-OFFLOAD checkpointing: saves VRAM
        # but pays a large H2D/D2H tax — measured ~11 min/step here. On this GB10
        # (119.6 GB; batch4@8192 ≈ 20 GB per the config) we have ~100 GB headroom,
        # so standard checkpointing (True) avoids the offload and is far faster.
        # Override with train.gradient_checkpointing: "unsloth" | true | false.
        use_gradient_checkpointing=(
            _gc if isinstance(_gc := cfg.train.get("gradient_checkpointing", True), str)
            else bool(_gc)
        ),
        random_state=int(cfg.seed),
        use_rslora=bool(lora.get("use_rslora", False)),
    )

    # ---- Dataset: render to text; train_on_responses_only masks later ----
    train_file = cfg.data.get("train_file")
    if not train_file:
        raise ValueError("cfg.data.train_file must point at the overlong-safe EXP5 blend.")
    processed_file = resolve_path(train_file)
    if not processed_file.exists():
        raise FileNotFoundError(
            f"Training file not found: {processed_file}. Run "
            "scripts/prepare_exp5_blend.py to produce the overlong-safe blend."
        )

    rows = _load_rows(processed_file)
    log.info("Loaded %d rows from %s", len(rows), processed_file)

    def _render_text(row: dict) -> dict:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools") or None,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,   # documented no-op for training; explicit
        )
        return {"text": text}

    # Render to plain text in Python BEFORE handing anything to Arrow. Building a
    # Dataset directly from the raw rows makes `datasets` infer an Arrow schema
    # over the heterogeneous nested JSON (tools/messages); that fails with
    # "ArrowInvalid: cannot mix list and non-list" when a nested field is a list
    # in some rows and a scalar/dict in others. A flat {"text": str} column is safe.
    ds = Dataset.from_list([_render_text(r) for r in rows])

    val_fraction = float(cfg.data.get("val_fraction", 0.05))
    split_seed = int(cfg.data.get("split_seed", 1234))
    if overfit:
        train_ds = ds.select(range(1))
        val_ds = ds.select(range(0))
        log.warning("OVERFIT MODE: training on 1 example to verify masking/format wiring.")
    elif val_fraction > 0 and len(ds) > 20:
        split = ds.train_test_split(test_size=val_fraction, seed=split_seed)
        train_ds, val_ds = split["train"], split["test"]
        max_val = int(cfg.data.get("max_val_examples", 500))
        if len(val_ds) > max_val:
            val_ds = val_ds.select(range(max_val))
    else:
        train_ds, val_ds = ds, ds.select(range(0))

    # ---- W&B auth pre-flight (must run before SFTConfig so wandb.init never
    #      sees a missing key and tries to prompt interactively) ----
    _ensure_wandb_auth(log)

    # ---- SFTConfig (dynamic injection of valid cfg.train keys) ----
    max_steps = int(cfg.train.get("max_steps", -1))
    if overfit and max_steps <= 0:
        max_steps = 20
        log.info("OVERFIT MODE: capping max_steps=20")

    import inspect
    valid_sft = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    sft_kwargs = {
        "output_dir": str(output_root),
        "run_name": cfg.get("run_name"),
        "max_steps": max_steps,
        "max_length": max_seq,
        "dataset_text_field": "text",
        "packing": False,
        "seed": int(cfg.seed),
    }
    for k, v in cfg.train.items():
        if k in ("overfit_single_batch", "gradient_checkpointing"):
            continue  # GC handled by Unsloth ("unsloth" mode); don't double-enable
        if k == "group_by_length":
            # Newer TRL exposes train_sampling_strategy="group_by_length"; the
            # pinned TRL 0.22.2 does not — there it's the inherited
            # TrainingArguments.group_by_length bool. Pick whichever this
            # version actually accepts.
            if v:
                if "train_sampling_strategy" in valid_sft:
                    sft_kwargs.setdefault("train_sampling_strategy", "group_by_length")
                elif "group_by_length" in valid_sft:
                    sft_kwargs["group_by_length"] = True
                else:
                    log.debug("Neither train_sampling_strategy nor group_by_length "
                              "is a valid SFTConfig param; skipping length grouping.")
            continue
        if k in valid_sft:
            sft_kwargs[k] = list(v) if (k == "report_to" and isinstance(v, list)) else v
        else:
            log.debug("train.%s is not a valid SFTConfig param; ignoring.", k)

    sft_config = SFTConfig(**sft_kwargs)

    # ---- Callbacks + reliability ----
    callbacks = [CleanLogCallback()]
    if overfit:
        callbacks.append(OverfitSanityCallback())
    watchdog = _build_watchdog(cfg, notifier)
    if watchdog is not None:
        callbacks.append(watchdog.callback)
    status_store = StatusStore(resolve_path(cfg.paths.get("runtime", "./runtime")) / "status.json")
    status_cb = _build_status_callback(cfg, status_store, notifier, watchdog is not None)
    callbacks.append(status_cb)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    # ---- Assistant-only masking (== response_only=True; leakage-proven safe) ----
    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    if watchdog is not None:
        watchdog.start()
    try:
        notifier.send_start(checkpoint=resume_checkpoint)
        log.info("Starting Unsloth NF4 QLoRA training (seq=%d, rows=%d)", max_seq, len(train_ds))
        trainer.train(resume_from_checkpoint=resume_checkpoint)
        log.info("Training complete")
    except Exception as exc:
        status_cb.mark_failed()
        notifier.send_failure(reason=str(exc), traceback_str=_traceback_mod.format_exc())
        raise
    finally:
        if watchdog is not None:
            watchdog.stop()

    final_dir = output_root / "final"
    trainer.model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    log.info("Saved adapter to %s", final_dir)
    notifier.send_complete(str(final_dir))
    return final_dir


# --------------------------------------------------------------------------- #
# Helpers (self-contained; mirror trainer.py so this path survives its removal)
# --------------------------------------------------------------------------- #

def _ensure_wandb_auth(log) -> bool:
    """Ensure W&B can initialise without prompting for a key interactively.

    When training is launched via nohup / Docker without a tty, W&B crashes
    with UsageError: "No API key configured. Use `wandb login` to log in."
    because it cannot open an interactive prompt.

    Resolution order:
      1. WANDB_API_KEY already in env  → nothing to do.
      2. Key found in ~/.netrc         → copy into WANDB_API_KEY.
      3. Key found in ~/.config/wandb/settings (plain text, written by some
         versions of `wandb login`)   → copy into WANDB_API_KEY.
      4. No key anywhere              → set WANDB_MODE=disabled so training
                                        continues without W&B rather than crashing.

    Returns True if W&B auth is available, False if it was disabled.
    """
    import netrc as _netrc
    import os

    # Belt-and-suspenders: train.py already sanitizes, but Docker --env-file
    # injects polluted values before Python starts; re-run here before wandb.init.
    sanitize_process_env()

    if os.environ.get("WANDB_API_KEY"):
        log.info("W&B: WANDB_API_KEY already set in environment.")
        return True

    # ~/.netrc is written by `wandb login` on interactive terminals.
    for host in ("api.wandb.ai", "wandb.ai"):
        try:
            auth = _netrc.netrc().authenticators(host)
            if auth and auth[2]:
                os.environ["WANDB_API_KEY"] = auth[2]
                log.info("W&B: API key loaded from ~/.netrc (host=%s).", host)
                return True
        except Exception:
            pass

    # Some wandb versions write a plain settings file.
    settings_path = Path.home() / ".config" / "wandb" / "settings"
    if settings_path.exists():
        try:
            for line in settings_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("api_key") and "=" in line:
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key:
                        os.environ["WANDB_API_KEY"] = key
                        log.info("W&B: API key loaded from %s.", settings_path)
                        return True
        except Exception:
            pass

    log.warning(
        "W&B: no API key found in env, ~/.netrc, or ~/.config/wandb/settings. "
        "Setting WANDB_MODE=disabled so training continues without W&B. "
        "To enable W&B: run `wandb login` on the host before launching, or "
        "pass WANDB_API_KEY=<key> in the environment."
    )
    os.environ["WANDB_MODE"] = "disabled"
    return False


def _load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_notifier(cfg: DotDict) -> TrainingNotifier:
    nc = cfg.get("notifications", DotDict({}))
    return TrainingNotifier(
        run_name=cfg.get("run_name", "unknown"),
        discord_webhook=nc.get("discord_webhook") or None,
        telegram_bot_token=nc.get("telegram_bot_token") or None,
        telegram_chat_id=str(nc.get("telegram_chat_id") or "") or None,
        generic_webhook=nc.get("generic_webhook") or None,
        enabled=bool(nc.get("enabled", False)),
    )


def _build_watchdog(cfg: DotDict, notifier: TrainingNotifier):
    wd = cfg.get("watchdog", DotDict({}))
    if not wd.get("enabled", False):
        return None
    from .watchdog import TrainingWatchdog
    grace = wd.get("grace_period_seconds")
    return TrainingWatchdog(
        stall_timeout_minutes=float(wd.get("stall_timeout_minutes", 30)),
        fail_on_stall=bool(wd.get("fail_on_stall", False)),
        poll_interval_seconds=float(wd.get("poll_interval_seconds", 60)),
        grace_period_seconds=float(grace) if grace is not None else None,
        notifier=notifier,
    )


def _build_status_callback(cfg, store, notifier, watchdog_active) -> StatusCallback:
    nc = cfg.get("notifications", DotDict({}))
    heartbeat_on = bool(nc.get("daily_heartbeat", False))
    interval_s = float(nc.get("heartbeat_interval_hours", 24)) * 3600.0 if heartbeat_on else 0.0
    return StatusCallback(
        store=store,
        notifier=notifier,
        run_name=cfg.get("run_name", "unknown"),
        watchdog_active=watchdog_active,
        notifications_enabled=bool(nc.get("enabled", False)),
        heartbeat_interval_s=interval_s,
    )


def _persist_resolved_config(cfg: DotDict, output_dir: Path) -> None:
    def _plain(d):
        if isinstance(d, dict):
            return {k: _plain(v) for k, v in d.items()}
        if isinstance(d, list):
            return [_plain(v) for v in d]
        return d
    with open(output_dir / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(_plain(cfg), f, indent=2)


def _is_valid_checkpoint(ckpt: Path) -> tuple[bool, str]:
    state_path = ckpt / "trainer_state.json"
    if not state_path.exists():
        return False, "missing trainer_state.json"
    try:
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
    except Exception as exc:
        return False, f"unreadable trainer_state.json: {exc}"
    if state.get("global_step", 0) <= 0:
        return False, "global_step<=0"
    if not (ckpt / "adapter_config.json").exists():
        return False, "missing adapter_config.json"
    if not ((ckpt / "adapter_model.safetensors").exists() or (ckpt / "adapter_model.bin").exists()):
        return False, "missing adapter weights"
    return True, f"step={state['global_step']}"


def _resolve_resume_checkpoint(resume: str, output_root: Path) -> Optional[str]:
    if resume == "none":
        log.info("[Resume] disabled — starting fresh")
        return None
    if resume in ("auto", "latest"):
        if not output_root.exists():
            return None
        ckpts = sorted(
            (int(p.name.split("-", 1)[1]), p)
            for p in output_root.iterdir()
            if p.is_dir() and p.name.startswith("checkpoint-") and p.name.split("-", 1)[1].isdigit()
        )
        for _step, ckpt in reversed(ckpts):
            valid, reason = _is_valid_checkpoint(ckpt)
            if valid:
                log.info("[Resume] resuming from %s (%s)", ckpt.name, reason)
                return str(ckpt)
            log.warning("[Resume] skipping %s: %s", ckpt.name, reason)
        log.info("[Resume] no valid checkpoint — starting fresh")
        return None
    ckpt = Path(resume)
    valid, reason = _is_valid_checkpoint(ckpt)
    if not valid:
        raise ValueError(f"[Resume] specified checkpoint invalid: {reason} ({ckpt})")
    log.info("[Resume] resuming from %s (%s)", ckpt, reason)
    return str(ckpt)
