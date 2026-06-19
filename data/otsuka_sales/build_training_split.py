"""Prepare the Otsuka sales DPO pairs for training (no training here — prep only).

Takes the raw curated pairs (`otsuka_sales_dpo.json`, plain prompt/chosen/rejected)
and produces TRL-DPO-ready train/val JSONL where each `prompt` is *pre-rendered*
with the copilot system prompt + Qwen3 chat template. This matches how the repo's
DPO trainer consumes data: `src/toolcall_lm/training/dpo_trainer.py` loads
prompt/chosen/rejected strings and does NOT re-apply a template, so the
prompt/completion boundary must already be in chat format.

The `chosen` / `rejected` strings stay as the raw assistant advice (the trainer
appends the completion + EOS).

Rendering: tries the real tokenizer's chat template (Qwen3, thinking disabled);
falls back to the hard-coded Qwen `<|im_start|>` format if transformers / the
model aren't importable in this env. Either way the on-disk format is identical
in structure to the existing `data/train/preference/dpo_pairs.jsonl`.

Usage (run from repo root):
    python data/otsuka_sales/build_training_split.py \\
        --input  data/otsuka_sales/otsuka_sales_dpo.json \\
        --model  /home/team-a/Desktop/qwen3 \\
        --val-frac 0.1
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SALES_SYSTEM_PROMPT = (
    "あなたは大塚商会のトップ営業の判断力を備えたAI営業コパイロットです。"
    "若手営業からの相談に対し、関係構築・リスク回避・長期的信頼を重視した"
    "ベテランの助言を、戦略的な理由とともに簡潔な敬体で示してください。"
    "安易な値引きや、メールでの追客の繰り返し、情シス（IT担当）の軽視、"
    "競合の批判、決裁者への強引な接触は避けます。"
)


def _render_prompt_with_tokenizer(model_path: str, user_msg: str) -> str | None:
    """Render system+user with the real chat template (thinking disabled)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        msgs = [
            {"role": "system", "content": SALES_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Older template without the enable_thinking kwarg.
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
    except Exception:
        return None


def _render_prompt_fallback(user_msg: str) -> str:
    """Hard-coded Qwen `<|im_start|>` chat format (matches dpo_pairs.jsonl)."""
    return (
        f"<|im_start|>system\n{SALES_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path,
                    default=repo_root / "data/otsuka_sales/otsuka_sales_dpo.json")
    ap.add_argument("--out-dir", type=Path,
                    default=repo_root / "data/otsuka_sales")
    ap.add_argument("--model", type=str, default="/home/team-a/Desktop/qwen3",
                    help="Model path for the chat template (falls back if unavailable).")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pairs = json.loads(args.input.read_text(encoding="utf-8"))
    print(f"Loaded {len(pairs)} pairs from {args.input}")

    # Probe the tokenizer once on the first prompt; if it works use it for all.
    probe = _render_prompt_with_tokenizer(args.model, pairs[0]["prompt"])
    use_tok = probe is not None
    print("Prompt rendering:", "real chat template" if use_tok
          else "hard-coded Qwen <|im_start|> fallback")

    rendered = []
    for p in pairs:
        prompt = (_render_prompt_with_tokenizer(args.model, p["prompt"]) if use_tok
                  else _render_prompt_fallback(p["prompt"]))
        rendered.append({"prompt": prompt, "chosen": p["chosen"],
                         "rejected": p["rejected"]})

    rng = random.Random(args.seed)
    rng.shuffle(rendered)
    n_val = max(1, round(len(rendered) * args.val_frac))
    val, train = rendered[:n_val], rendered[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "otsuka_sales_dpo_train.jsonl"
    val_path = args.out_dir / "otsuka_sales_dpo_val.jsonl"
    for path, rows in ((train_path, train), (val_path, val)):
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(train)} train -> {train_path}")
    print(f"Wrote {len(val)} val   -> {val_path}")
    print("\nSample rendered prompt:\n" + rendered[0]["prompt"][:400])


if __name__ == "__main__":
    main()
