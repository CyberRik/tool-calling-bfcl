"""Smoke test: load checkpoint + dataset, run one forward pass + one generation.

Run this immediately after validate_checkpoint.py passes, before launching
the full training run. Catches tokenisation mismatches and masking issues
that static validation cannot detect.

Usage:
    python scripts/smoke_test.py --checkpoint outputs/checkpoints/blended_exp2/final

Exits 0 on PASS, 1 on any FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

DATASET = Path("data/train/processed/train_with_toolmind_10k.jsonl")
SAMPLE_ROWS = 4       # rows to load; forward pass runs on the first one
MAX_SEQ_LEN = 2048
MAX_NEW_TOKENS = 64


# ── helpers ───────────────────────────────────────────────────────────────────

_results: list[tuple[str, str, str]] = []


def _record(step: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    _results.append((step, status, detail))
    marker = "✓" if ok else "✗"
    print(f"  [{marker}] {step:<45s}  {status}  {detail}")


def _print_summary() -> bool:
    passed = sum(1 for _, s, _ in _results if s == "PASS")
    failed = sum(1 for _, s, _ in _results if s == "FAIL")
    print()
    print("=" * 60)
    if failed == 0:
        print(f"  SMOKE TEST: PASS  ({passed}/{passed} steps passed)")
        print("  Checkpoint is ready for training.")
    else:
        print(f"  SMOKE TEST: FAIL  ({failed} step(s) failed, {passed} passed)")
        print("  Do not launch training until all steps pass.")
    print("=" * 60)
    return failed == 0


# ── steps ─────────────────────────────────────────────────────────────────────

def step_load_tokenizer(ckpt: Path):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _record("tokenizer loads", True, f"vocab={len(tok)}")
        return tok
    except Exception as exc:
        _record("tokenizer loads", False, str(exc)[:150])
        return None


def step_load_model(ckpt: Path):
    try:
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM

        peft_cfg = PeftConfig.from_pretrained(str(ckpt))
        model = AutoModelForCausalLM.from_pretrained(
            peft_cfg.base_model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(ckpt))
        model.eval()
        device = str(next(model.parameters()).device)
        _record("model+adapter loads", True, f"device={device}")
        return model
    except Exception as exc:
        _record("model+adapter loads", False, str(exc)[:150])
        traceback.print_exc()
        return None


def step_load_dataset():
    try:
        if not DATASET.exists():
            _record("dataset file exists", False, str(DATASET))
            return None
        rows = []
        with open(DATASET, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
                if len(rows) >= SAMPLE_ROWS:
                    break
        ok = len(rows) == SAMPLE_ROWS
        _record("dataset loads (4 rows)", ok, f"got {len(rows)} rows  path={DATASET.name}")
        return rows if ok else None
    except Exception as exc:
        _record("dataset loads (4 rows)", False, str(exc)[:150])
        return None


def step_tokenize(tok, rows):
    if tok is None or rows is None:
        _record("tokenize first example", False, "skipped — missing tokenizer or data")
        return None
    try:
        row = rows[0]
        msgs = row["messages"]
        tools = row.get("tools")
        text = tok.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
        )
        enc = tok(text, return_tensors="pt", max_length=MAX_SEQ_LEN, truncation=True)
        seq_len = enc["input_ids"].shape[1]
        ok = seq_len > 0
        _record("tokenize first example", ok, f"seq_len={seq_len}")
        return enc if ok else None
    except Exception as exc:
        _record("tokenize first example", False, str(exc)[:150])
        return None


def step_forward_pass(model, enc):
    if model is None or enc is None:
        _record("forward pass (loss finite)", False, "skipped — missing model or encoding")
        return False
    try:
        import math
        import torch

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])

        loss = out.loss.item()
        ok = not math.isnan(loss) and not math.isinf(loss) and loss > 0
        _record("forward pass (loss finite)", ok, f"loss={loss:.4f}")
        return ok
    except Exception as exc:
        _record("forward pass (loss finite)", False, str(exc)[:150])
        traceback.print_exc()
        return False


def step_generation(model, tok, enc):
    if model is None or tok is None or enc is None:
        _record("generation produces output", False, "skipped — missing model/tokenizer/encoding")
        return
    try:
        import torch

        device = next(model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_tokens = out.shape[1] - input_ids.shape[1]
        response = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=False)
        ok = new_tokens > 0
        _record("generation produces output", ok, f"new_tokens={new_tokens}  preview={response[:60]!r}")
    except Exception as exc:
        _record("generation produces output", False, str(exc)[:150])
        traceback.print_exc()


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test a checkpoint before training.")
    parser.add_argument(
        "--checkpoint", required=True,
        help="Path to the LoRA checkpoint directory (e.g. outputs/checkpoints/blended_exp2/final).",
    )
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)

    print("=" * 60)
    print(f"  Smoke test: {ckpt}")
    print(f"  Dataset:    {DATASET}")
    print("=" * 60)

    tok   = step_load_tokenizer(ckpt)
    model = step_load_model(ckpt)
    rows  = step_load_dataset()
    enc   = step_tokenize(tok, rows)
    step_forward_pass(model, enc)
    step_generation(model, tok, enc)

    all_passed = _print_summary()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
