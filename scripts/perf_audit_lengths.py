"""Length-distribution + padding-waste analysis for the EXP5 blend.

Quantifies the dataloader/packing bottleneck WITHOUT a GPU: tokenize a sample
of the real blend with the production chat template, then compute how many
tokens are actually *computed* under the current regime (batch padding, no
packing) vs the useful (non-pad) tokens. The ratio is the throughput left on
the table by packing=False / padding_free off.

    python scripts/perf_audit_lengths.py \
        --model /home/team-a/Desktop/qwen3 \
        --data data/train/processed/exp5_blend_8192safe.jsonl \
        --sample 6000 --batch 4 --seq 8192
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from transformers import AutoTokenizer


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/team-a/Desktop/qwen3")
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(line)
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.sample]

    lengths = []
    by_src: dict[str, list] = {}
    for raw in rows:
        r = json.loads(raw)
        text = tok.apply_chat_template(
            r["messages"], tools=r.get("tools") or None,
            tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        n = min(n, args.seq)  # blend is pre-capped; clamp defensively
        lengths.append(n)
        src = r.get("source") or r.get("dataset") or r.get("tag") or "untagged"
        by_src.setdefault(src, []).append(n)

    total_useful = sum(lengths)

    # Regime 1: random order, dynamic per-batch padding to batch max (current).
    def padded_cost(order):
        cost = 0
        for i in range(0, len(order), args.batch):
            chunk = order[i:i + args.batch]
            cost += max(chunk) * len(chunk)
        return cost

    rnd = list(lengths)
    random.Random(7).shuffle(rnd)
    cost_random = padded_cost(rnd)

    # Regime 2: group_by_length (sorted) — padding to batch max within sorted bins.
    cost_sorted = padded_cost(sorted(lengths))

    # Regime 3: packing to seq (greedy fill) — near-zero waste, capped at seq.
    packed_seqs, cur = 0, 0
    for n in sorted(lengths, reverse=True):
        if cur + n > args.seq:
            packed_seqs += 1
            cur = 0
        cur += n
    if cur:
        packed_seqs += 1
    cost_packed = packed_seqs * args.seq

    print("=== Length distribution (tokens, real Qwen3 template) ===")
    print(f"n={len(lengths)}  mean={statistics.mean(lengths):.0f}  "
          f"p50={pct(lengths,50)}  p90={pct(lengths,90)}  p95={pct(lengths,95)}  "
          f"p99={pct(lengths,99)}  max={max(lengths)}")
    over = sum(1 for x in lengths if x >= args.seq)
    print(f">= seq({args.seq}): {over} ({100*over/len(lengths):.2f}%)")
    print()
    for src, xs in sorted(by_src.items()):
        print(f"  [{src}] n={len(xs)} mean={statistics.mean(xs):.0f} "
              f"p50={pct(xs,50)} p95={pct(xs,95)} max={max(xs)}")
    print()
    print("=== Compute cost (token-positions processed per epoch-equivalent) ===")
    print(f"useful (non-pad) tokens         : {total_useful:,}")
    print(f"R1 random + batch-pad (CURRENT) : {cost_random:,}  "
          f"efficiency={100*total_useful/cost_random:.1f}%  "
          f"waste_mult={cost_random/total_useful:.2f}x")
    print(f"R2 group_by_length + batch-pad  : {cost_sorted:,}  "
          f"efficiency={100*total_useful/cost_sorted:.1f}%  "
          f"waste_mult={cost_sorted/total_useful:.2f}x")
    print(f"R3 packing to seq (or padding_free): {cost_packed:,}  "
          f"efficiency={100*total_useful/cost_packed:.1f}%  "
          f"waste_mult={cost_packed/total_useful:.2f}x")
    print()
    print(f"==> Potential speedup R1->R3 (packing): {cost_random/cost_packed:.2f}x")
    print(f"==> Potential speedup R1->R2 (group_by_length): {cost_random/cost_sorted:.2f}x")


if __name__ == "__main__":
    main()
