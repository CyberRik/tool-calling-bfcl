"""Offline overlong-safety pre-pass for the EXP5 blend (Unsloth NF4 QLoRA).

WHY THIS EXISTS
---------------
Unsloth/TRL truncate at ``max_seq_length`` with a blind right-cut. Audited on
the real Qwen3-8B chat template, 23.6% of ToolMind rows exceed 8192 tokens and
many have their *final assistant turn* (the training target) beyond the cut — a
blind cut would train on a window with no target or a bisected ``<tool_call>``,
silently degrading BFCL-multiturn / TauBench.

This pass renders every row exactly as training will (tools=..., enable_thinking
is a no-op for complete messages) and, for any row over the cap, applies the
repo's TURN-AWARE truncation (``truncate_to_max_length``): it drops whole old
turns (retrieval/tool text first) while preserving the system turn, the final
assistant target, and its immediate context. JSON / EOS / label integrity are
never broken. Rows that cannot fit even minimally are dropped (≈0.5% at 8192,
0% at >=12288 per the survival study).

Run this ONCE, offline, before training. The trainer then receives data where
every row is <= max_seq_length, so Unsloth never performs a blind cut.

    python scripts/prepare_exp5_blend.py \
        --in  data/train/processed/exp5_blend_50k.jsonl \
        --out data/train/processed/exp5_blend_8192safe.jsonl \
        --model Qwen/Qwen3-8B \
        --max-seq-length 8192

The cap MUST equal ``tokenizer.max_seq_length`` in the training config
(``configs/train_exp5_unsloth.yaml`` -> 8192, the production decision with
measured sanity evidence). ``scripts/validate_exp5_blend.py`` enforces this match
(manifest cap == config cap) before training so a stale cap can never reach the
trainer and cause a blind cut.

Writes the safe JSONL plus a sidecar ``<out>.manifest.json`` recording the row
accounting (kept / truncated / dropped, and per-source if rows carry a source
tag) so the run is auditable.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_SRC = Path(__file__).parent.parent / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from toolcall_lm.data.masking import truncate_to_max_length  # noqa: E402


def _render_len(messages: list[dict], tokenizer, tools) -> int:
    """Token length under the exact training render (tools + no gen prompt)."""
    return len(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
            # transformers >= 5 returns a BatchEncoding dict by default, whose
            # len() is the number of KEYS (2) — force the flat id list.
            return_dict=False,
        )
    )


def _source_of(row: dict) -> str:
    """Best-effort provenance tag for the manifest (falls back to 'untagged')."""
    for key in ("source_dataset", "subset_type", "source", "dataset", "category"):
        if key in row and row[key]:
            return f"{key}={row[key]}"
    return "untagged"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Turn-aware overlong-safety pre-pass for the EXP5 blend."
    )
    ap.add_argument("--in", dest="in_path", required=True, help="Input blend JSONL")
    ap.add_argument("--out", dest="out_path", required=True, help="Output safe JSONL")
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="Tokenizer source")
    # Default matches the production config cap (train_exp5_unsloth.yaml -> 8192).
    # Always pass --max-seq-length explicitly to be unambiguous; the default
    # exists only so a bare invocation produces the canonical 8192-safe blend.
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument(
        "--limit", type=int, default=0, help="Process only first N rows (0 = all)"
    )
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    if not in_path.exists():
        print(f"ERROR: input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading tokenizer: {args.model}", flush=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    cap = args.max_seq_length
    n_total = 0
    n_kept_untouched = 0
    n_truncated = 0
    n_dropped = 0
    per_source_dropped: Counter = Counter()
    per_source_truncated: Counter = Counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, encoding="utf-8") as fin, open(
        out_path, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            if args.limit and n_total >= args.limit:
                break
            row = json.loads(line)
            n_total += 1
            messages = row["messages"]
            tools = row.get("tools") or None
            src = _source_of(row)

            if _render_len(messages, tokenizer, tools) <= cap:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_kept_untouched += 1
                continue

            trimmed = truncate_to_max_length(messages, tokenizer, cap, tools=tools)
            if trimmed is None:
                n_dropped += 1
                per_source_dropped[src] += 1
                continue

            row["messages"] = trimmed
            row["_overlong_truncated"] = True
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_truncated += 1
            per_source_truncated[src] += 1

            if n_total % 5000 == 0:
                print(f"  ...{n_total} rows", flush=True)

    n_written = n_kept_untouched + n_truncated
    manifest = {
        "input": str(in_path),
        "output": str(out_path),
        "model": args.model,
        "max_seq_length": cap,
        "rows_in": n_total,
        "rows_written": n_written,
        "kept_untouched": n_kept_untouched,
        "turn_truncated": n_truncated,
        "dropped_cannot_fit": n_dropped,
        "retention_pct": round(100.0 * n_written / n_total, 3) if n_total else 0.0,
        "truncated_by_source": dict(per_source_truncated),
        "dropped_by_source": dict(per_source_dropped),
    }
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fm:
        json.dump(manifest, fm, indent=2)

    print("\n" + "=" * 60)
    print(f"  EXP5 overlong-safety pre-pass @ max_seq_length={cap}")
    print("=" * 60)
    print(f"  rows in           : {n_total}")
    print(f"  kept untouched    : {n_kept_untouched}")
    print(f"  turn-truncated    : {n_truncated}")
    print(f"  dropped (no fit)  : {n_dropped}")
    print(f"  rows written      : {n_written}  ({manifest['retention_pct']}% retained)")
    print(f"  manifest          : {manifest_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
