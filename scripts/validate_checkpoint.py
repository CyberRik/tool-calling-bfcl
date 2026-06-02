"""Validate that a LoRA checkpoint is loadable and produces coherent output.

Usage:
    python scripts/validate_checkpoint.py --checkpoint outputs/checkpoints/blended_exp2/final

Exits 0 on PASS, 1 on any FAIL. All steps are independent; a failure in one
step does not skip later ones so you get the full picture in one run.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path


# ── helpers ───────────────────────────────────────────────────────────────────

_results: list[tuple[str, str, str]] = []   # (step, status, detail)


def _record(step: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    _results.append((step, status, detail))
    marker = "✓" if ok else "✗"
    print(f"  [{marker}] {step:<40s}  {status}  {detail}")


def _print_summary() -> bool:
    passed = sum(1 for _, s, _ in _results if s == "PASS")
    failed = sum(1 for _, s, _ in _results if s == "FAIL")
    print()
    print("=" * 60)
    if failed == 0:
        print(f"  RESULT: PASS  ({passed}/{passed} checks passed)")
    else:
        print(f"  RESULT: FAIL  ({failed} check(s) failed, {passed} passed)")
    print("=" * 60)
    return failed == 0


# ── validation steps ──────────────────────────────────────────────────────────

def check_directory(ckpt: Path) -> bool:
    exists = ckpt.exists() and ckpt.is_dir()
    _record("directory exists", exists, str(ckpt) if not exists else "")
    return exists


def check_peft_config(ckpt: Path) -> dict | None:
    try:
        from peft import PeftConfig
        cfg = PeftConfig.from_pretrained(str(ckpt))
        detail = f"r={cfg.r}  alpha={cfg.lora_alpha}  base={cfg.base_model_name_or_path}"
        _record("PeftConfig loads", True, detail)
        return cfg
    except Exception as exc:
        _record("PeftConfig loads", False, str(exc))
        return None


def check_tokenizer(ckpt: Path) -> object | None:
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
        has_template = tok.chat_template is not None
        detail = f"vocab={len(tok)}  chat_template={'yes' if has_template else 'MISSING'}"
        ok = has_template
        _record("tokenizer loads", ok, detail)
        if not has_template:
            print("    NOTE: chat_template is required for tool-call formatting.")
        return tok if ok else None
    except Exception as exc:
        _record("tokenizer loads", False, str(exc))
        return None


def check_model(ckpt: Path, peft_cfg) -> object | None:
    if peft_cfg is None:
        _record("model+adapter loads", False, "skipped — PeftConfig failed")
        return None
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base_name = peft_cfg.base_model_name_or_path
        model = AutoModelForCausalLM.from_pretrained(
            base_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(ckpt))
        model.eval()

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        device = str(next(model.parameters()).device)
        detail = f"device={device}  trainable_params={trainable:,}"
        _record("model+adapter loads", True, detail)
        return model
    except Exception as exc:
        _record("model+adapter loads", False, str(exc)[:200])
        traceback.print_exc()
        return None


def check_inference(model, tok) -> None:
    if model is None or tok is None:
        _record("inference produces tool call", False, "skipped — model or tokenizer missing")
        return
    try:
        import torch

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string", "description": "City name"}},
                        "required": ["location"],
                    },
                },
            }
        ]
        messages = [{"role": "user", "content": "What is the weather in Paris?"}]

        text = tok.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(next(model.parameters()).device)

        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=128,
                do_sample=False,
                temperature=None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )

        response = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
        # A valid tool call contains a function name from the tools list.
        has_tool_call = "get_weather" in response
        detail = f"response[:100]={response[:100]!r}"
        _record("inference produces tool call", has_tool_call, detail)
    except Exception as exc:
        _record("inference produces tool call", False, str(exc)[:200])
        traceback.print_exc()


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a LoRA checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to the checkpoint directory.")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)

    print("=" * 60)
    print(f"  Checkpoint validation: {ckpt}")
    print("=" * 60)

    if not check_directory(ckpt):
        _print_summary()
        sys.exit(1)

    peft_cfg = check_peft_config(ckpt)
    tok = check_tokenizer(ckpt)
    model = check_model(ckpt, peft_cfg)
    check_inference(model, tok)

    all_passed = _print_summary()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
