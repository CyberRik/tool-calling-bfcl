"""DoRA BF16 smoke test -- Tests A through E.

Validates the DoRA experimental training path without running a full training
loop. Designed to be run on the DGX Spark after pushing code changes.

Tests:
  A  Config load: verify LoraConfig.use_dora == True
  B  Model wrap: load Qwen3-8B and apply PEFT DoRA successfully
  C  Forward pass: loss is finite and non-NaN on dummy input
  D  Adapter save/reload: adapter_config.json contains use_dora=true
  E  Merge + unload: merged model saves without error

Usage (on DGX Spark):
  cd /path/to/ToolCallLM
  python scripts/smoke_test_dora.py

Exit code 0 = all tests passed.
Exit code 1 = one or more tests failed (details printed above).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"
results: list[tuple[str, str, str]] = []  # (label, status, detail)


def report(label: str, status: str, detail: str = "") -> None:
    results.append((label, status, detail))
    tag = {PASS: "\033[32mPASS\033[0m", FAIL: "\033[31mFAIL\033[0m", SKIP: "\033[33mSKIP\033[0m"}.get(status, status)
    print(f"  {tag}  {label}" + (f": {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Test A -- Config load
# ---------------------------------------------------------------------------

def test_a_config_load() -> dict[str, Any] | None:
    section("Test A: Config load")
    try:
        from toolcall_lm.utils.config import load_config
        from toolcall_lm.training.lora_config import build_lora_config

        cfg = load_config("configs/train_dora_bf16.yaml")
        lora_config = build_lora_config(dict(cfg.lora), quant_cfg=dict(cfg.quantization))

        assert lora_config.use_dora is True, f"use_dora={lora_config.use_dora!r}, expected True"
        report("A.1  LoraConfig.use_dora == True", PASS)

        # Sanity: verify inherited hyperparameters are unchanged
        assert lora_config.r == 16, f"r={lora_config.r}"
        assert lora_config.lora_alpha == 32, f"lora_alpha={lora_config.lora_alpha}"
        assert lora_config.lora_dropout == 0.05, f"lora_dropout={lora_config.lora_dropout}"
        report("A.2  Inherited hyperparameters (r=16, alpha=32, dropout=0.05)", PASS)

        quant_mode = cfg.quantization.get("mode", "none")
        assert quant_mode == "none", f"quantization.mode={quant_mode!r}, expected none"
        report("A.3  quantization.mode == none", PASS)

        return {"cfg": cfg, "lora_config": lora_config}

    except Exception as exc:
        report("A    Config load", FAIL, str(exc))
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Test B -- Model wrap with DoRA
# ---------------------------------------------------------------------------

def test_b_model_wrap(lora_config: Any) -> Any | None:
    section("Test B: Model wrap (Qwen3-8B + DoRA)")
    try:
        import torch
        from transformers import AutoModelForCausalLM
        from peft import get_peft_model

        from toolcall_lm.utils.config import load_config as _load_cfg
        _cfg = _load_cfg("configs/train_dora_bf16.yaml")
        model_name = _cfg.model.name
        print(f"  Loading {model_name} in BF16 ...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
            local_files_only=Path(model_name).is_dir(),
        )
        report("B.1  Base model loaded", PASS)

        model = get_peft_model(model, lora_config)
        report("B.2  PEFT DoRA adapter applied", PASS)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        pct = 100.0 * trainable / max(1, total)
        report(f"B.3  Trainable params: {trainable:,} / {total:,} ({pct:.3f}%)", PASS)

        # DoRA adds magnitude vectors; trainable count should be slightly higher
        # than standard LoRA at the same rank - just assert it's reasonable
        assert 0 < pct < 10, f"Unexpected trainable fraction: {pct:.2f}%"
        report("B.4  Trainable fraction in expected range (0-10%)", PASS)

        return model

    except Exception as exc:
        report("B    Model wrap", FAIL, str(exc))
        traceback.print_exc()
        return None


# ---------------------------------------------------------------------------
# Test C -- Forward pass
# ---------------------------------------------------------------------------

def test_c_forward_pass(model: Any) -> bool:
    section("Test C: Forward pass (dummy input)")
    try:
        import torch

        device = next(model.parameters()).device
        vocab_size = model.config.vocab_size

        # Dummy tokenized input: batch=1, seq_len=16
        seq_len = 16
        input_ids = torch.randint(1, vocab_size, (1, seq_len), device=device)
        labels = input_ids.clone()
        labels[:, :4] = -100  # mask first 4 tokens

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=labels)

        loss = outputs.loss
        assert loss is not None, "outputs.loss is None"
        loss_val = loss.item()

        report(f"C.1  Loss exists and is a scalar ({loss_val:.4f})", PASS)

        assert math.isfinite(loss_val), f"loss is not finite: {loss_val}"
        report("C.2  Loss is finite (no inf)", PASS)

        assert not math.isnan(loss_val), f"loss is NaN"
        report("C.3  Loss is not NaN", PASS)

        return True

    except Exception as exc:
        report("C    Forward pass", FAIL, str(exc))
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Test D -- Save and reload adapter
# ---------------------------------------------------------------------------

def test_d_save_reload(model: Any) -> Path | None:
    section("Test D: Adapter save and reload")
    tmp_dir = Path(tempfile.mkdtemp(prefix="dora_smoke_"))
    save_path = tmp_dir / "adapter"
    try:
        model.save_pretrained(str(save_path))
        report("D.1  Adapter saved", PASS)

        # Inspect adapter_config.json
        config_path = save_path / "adapter_config.json"
        assert config_path.exists(), "adapter_config.json not found"
        with open(config_path) as fh:
            adapter_cfg = json.load(fh)

        use_dora_saved = adapter_cfg.get("use_dora")
        assert use_dora_saved is True, f"use_dora in adapter_config.json = {use_dora_saved!r}"
        report("D.2  adapter_config.json contains use_dora=true", PASS)

        # Reload
        from peft import PeftModel
        import torch
        from transformers import AutoModelForCausalLM

        base_name = model.config._name_or_path
        base = AutoModelForCausalLM.from_pretrained(
            base_name,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
            local_files_only=Path(base_name).is_dir(),
        )
        reloaded = PeftModel.from_pretrained(base, str(save_path))
        report("D.3  Adapter reloaded from disk", PASS)

        assert reloaded.peft_config["default"].use_dora is True
        report("D.4  Reloaded adapter has use_dora=True", PASS)

        return tmp_dir

    except Exception as exc:
        report("D    Save/reload", FAIL, str(exc))
        traceback.print_exc()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None


# ---------------------------------------------------------------------------
# Test E -- merge_and_unload
# ---------------------------------------------------------------------------

def test_e_merge_and_unload(model: Any, tmp_dir: Path) -> bool:
    section("Test E: merge_and_unload()")
    try:
        merged_path = tmp_dir / "merged"
        merged_model = model.merge_and_unload()
        report("E.1  merge_and_unload() succeeded", PASS)

        merged_model.save_pretrained(str(merged_path))
        report("E.2  Merged model saved to disk", PASS)

        # Quick sanity: config should exist and no longer reference LoRA
        merged_config = merged_path / "config.json"
        assert merged_config.exists(), "merged config.json not found"
        with open(merged_config) as fh:
            cfg_data = json.load(fh)
        # Merged model should not have peft_type in its config
        assert "peft_type" not in cfg_data, "merged config still contains peft_type"
        report("E.3  Merged config.json is clean (no peft_type)", PASS)

        return True

    except Exception as exc:
        report("E    merge_and_unload", FAIL, str(exc))
        traceback.print_exc()
        return False


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary() -> bool:
    section("Summary")
    failures = [r for r in results if r[1] == FAIL]
    for label, status, detail in results:
        tag = {"[PASS]": "PASS", "[FAIL]": "FAIL", "[SKIP]": "SKIP"}.get(status, status)
        print(f"  {tag:4s}  {label}" + (f": {detail}" if detail else ""))
    print()
    if failures:
        print(f"  {len(failures)} test(s) FAILED.")
        return False
    else:
        passed = sum(1 for r in results if r[1] == PASS)
        print(f"  All {passed} checks passed.")
        print()
        print("  Recommendation: READY for 50-step sanity run.")
        print("  Command:")
        print("    python scripts/train.py --config configs/train_dora_bf16_sanity50.yaml")
        return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    print("\nDoRA BF16 Smoke Test")
    print("Config: configs/train_dora_bf16.yaml")
    print()

    tmp_dir: Path | None = None

    # Test A
    a_result = test_a_config_load()
    if a_result is None:
        print_summary()
        return 1
    lora_config = a_result["lora_config"]

    # Test B
    model = test_b_model_wrap(lora_config)
    if model is None:
        print_summary()
        return 1

    # Test C
    test_c_forward_pass(model)

    # Test D
    tmp_dir = test_d_save_reload(model)

    # Test E - needs a fresh PEFT model (merge_and_unload consumes the adapter)
    if tmp_dir is not None:
        # Reload from the saved adapter for merge test
        try:
            import torch
            from transformers import AutoModelForCausalLM
            from peft import PeftModel
            from toolcall_lm.utils.config import load_config
            from toolcall_lm.training.lora_config import build_lora_config
            from peft import get_peft_model

            cfg = load_config("configs/train_dora_bf16.yaml")
            lc = build_lora_config(dict(cfg.lora))
            base_name = model.config._name_or_path
            base2 = AutoModelForCausalLM.from_pretrained(
                base_name,
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                trust_remote_code=True,
                local_files_only=Path(base_name).is_dir(),
            )
            model_for_merge = PeftModel.from_pretrained(base2, str(tmp_dir / "adapter"))
            test_e_merge_and_unload(model_for_merge, tmp_dir)
        except Exception as exc:
            report("E    merge_and_unload (setup)", FAIL, str(exc))
            traceback.print_exc()
    else:
        report("E    merge_and_unload", SKIP, "skipped because Test D failed")

    # Cleanup
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    ok = print_summary()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
