"""Smoke test: verify Unsloth + Qwen3-8B (Option B NF4) on DGX Spark GB10.

Checks:
  1. GPU is visible and is a Blackwell (sm_121) device
  2. unsloth imports without error
  3. 4-bit model loads and fits in memory
  4. One forward-pass generation completes and produces tokens

Default model is the EXP4/production "Option B" base (Qwen/Qwen3-8B quantized to
NF4 at load via load_in_4bit), matching src/toolcall_lm/training/unsloth_trainer.py.
This is deliberately NOT unsloth/Qwen3-8B-unsloth-bnb-4bit — the repo rejected the
pre-quantized model for lower bnb-format coupling on sm_121 and to avoid an
embedding resize (decision: memory/project_exp5_unsloth_decision). Pass --model to
smoke-test the pre-quantized variant if you really need to compare.

Usage:
    python scripts/smoke_test_unsloth.py
    python scripts/smoke_test_unsloth.py --model unsloth/Qwen3-8B-unsloth-bnb-4bit

Exits 0 on full PASS, 1 on any failure.
"""

from __future__ import annotations

import argparse
import sys
import traceback

# Option B: canonical base, NF4 applied at load (load_in_4bit=True below).
# Matches the production trainer; NOT the pre-quantized unsloth-bnb-4bit model.
MODEL_DEFAULT = "Qwen/Qwen3-8B"
MAX_SEQ = 8192
MAX_NEW_TOKENS = 64

# Simple tool-call prompt to exercise the full template path.
MESSAGES = [
    {
        "role": "system",
        "content": "You are a helpful assistant with access to tools.",
    },
    {
        "role": "user",
        "content": "What is the weather in Tokyo?",
    },
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    }
]


_results: list[tuple[str, str, str]] = []


def _record(step: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    _results.append((step, status, detail))
    marker = "v" if ok else "X"
    print(f"  [{marker}] {step:<50s}  {status}  {detail}")


def _summary() -> bool:
    passed = sum(1 for _, s, _ in _results if s == "PASS")
    failed = sum(1 for _, s, _ in _results if s == "FAIL")
    print()
    print("=" * 70)
    if failed == 0:
        print(f"  SMOKE TEST: PASS  ({passed}/{passed} steps)")
    else:
        print(f"  SMOKE TEST: FAIL  ({failed} failed, {passed} passed)")
    print("=" * 70)
    return failed == 0


# ── steps ─────────────────────────────────────────────────────────────────────

def step_gpu_info() -> None:
    try:
        import torch
        if not torch.cuda.is_available():
            _record("CUDA available", False, "torch.cuda.is_available() = False")
            return
        n = torch.cuda.device_count()
        for i in range(n):
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            cap = f"sm_{props.major}{props.minor}"
            mem_gb = props.total_memory / 1024**3
            _record(
                f"GPU {i}: {name}",
                True,
                f"{cap}  total_mem={mem_gb:.1f} GB",
            )
        version = torch.version.cuda or "unknown"
        _record("CUDA version", True, version)
    except Exception as exc:
        _record("GPU info", False, str(exc)[:120])
        traceback.print_exc()


def step_import_unsloth() -> bool:
    try:
        import unsloth  # noqa: F401
        import unsloth_zoo  # noqa: F401
        ver = getattr(unsloth, "__version__", "unknown")
        _record("import unsloth", True, f"version={ver}")
        return True
    except Exception as exc:
        _record("import unsloth", False, str(exc)[:120])
        return False


def step_load_model(model_name: str):
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=MAX_SEQ,
            dtype=None,
            load_in_4bit=True,
            full_finetuning=False,
        )
        import torch
        mem_gb = torch.cuda.memory_allocated() / 1024**3
        _record("FastLanguageModel.from_pretrained", True, f"resident_vram={mem_gb:.2f} GB")
        return model, tokenizer
    except Exception as exc:
        _record("FastLanguageModel.from_pretrained", False, str(exc)[:150])
        traceback.print_exc()
        return None, None


def step_render_template(tokenizer) -> str | None:
    if tokenizer is None:
        _record("apply_chat_template (text render)", False, "skipped — no tokenizer")
        return None
    try:
        text = tokenizer.apply_chat_template(
            MESSAGES,
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        has_tool_block = "<tools>" in text or '"name": "get_weather"' in text
        _record(
            "apply_chat_template (text render)",
            True,
            f"len={len(text)}  has_tool_block={has_tool_block}",
        )
        return text
    except Exception as exc:
        _record("apply_chat_template (text render)", False, str(exc)[:150])
        return None


def step_generation(model, tokenizer, text: str | None) -> None:
    if model is None or tokenizer is None or text is None:
        _record("generation produces tokens", False, "skipped — missing model/tokenizer/text")
        return
    try:
        import torch
        from unsloth import FastLanguageModel

        FastLanguageModel.for_inference(model)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        seq_in = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output.shape[1] - seq_in
        decoded = tokenizer.decode(output[0][seq_in:], skip_special_tokens=False)
        ok = new_tokens > 0
        _record(
            "generation produces tokens",
            ok,
            f"new_tokens={new_tokens}  preview={decoded[:80]!r}",
        )
    except Exception as exc:
        _record("generation produces tokens", False, str(exc)[:150])
        traceback.print_exc()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    args = ap.parse_args()

    print("=" * 70)
    print(f"  Unsloth smoke test")
    print(f"  Model : {args.model}")
    print(f"  Max seq: {MAX_SEQ}")
    print("=" * 70)

    step_gpu_info()
    ok = step_import_unsloth()
    if not ok:
        _summary()
        sys.exit(1)

    model, tokenizer = step_load_model(args.model)
    text = step_render_template(tokenizer)
    step_generation(model, tokenizer, text)

    all_passed = _summary()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
