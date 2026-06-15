"""Is max_seq_length=8192 justified? Per-source token-length distribution, the
share of training TIME (≈ Σ tokens at the measured flat ~600 tok/s) and of
attention compute (Σ L²) each source consumes, and cap-sensitivity.

    python scripts/analyze_seqlen_value.py \
        base=data/train/processed/exp4_base_30k.jsonl \
        toolmind=data/train/processed/toolmind_10k.jsonl \
        clarify=data/train/processed/synthetic_multiturn_clarify.jsonl \
        abstain=data/train/processed/synthetic_multiturn_abstain.jsonl \
        stoploop=data/train/processed/synthetic_multiturn_stop_loop_repaired.jsonl
"""
from __future__ import annotations
import argparse, json, random, statistics
from transformers import AutoTokenizer

CAPS = [2048, 4096, 6144, 8192]


def pct(xs, p):
    xs = sorted(xs); k = max(0, min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1)))))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/team-a/Desktop/qwen3")
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("inputs", nargs="+", help="label=path")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    srcs = []  # (label, lens_sampled, total_rows)
    for spec in args.inputs:
        label, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            rows = [l for l in f if l.strip()]
        total = len(rows)
        random.Random(0).shuffle(rows)
        lens = []
        for line in rows[: args.sample]:
            r = json.loads(line)
            text = tok.apply_chat_template(r["messages"], tools=r.get("tools") or None,
                tokenize=False, add_generation_prompt=False, enable_thinking=False)
            lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
        srcs.append((label, lens, total))

    # Scale sampled sums to full population (Σtokens ≈ time; ΣL² ≈ attention).
    rows_tot = sum(t for _, _, t in srcs)
    tok_tot = sum(statistics.mean(l) * t for _, l, t in srcs)
    l2_tot = sum((sum(x * x for x in l) / len(l)) * t for _, l, t in srcs)

    print(f"{'source':10} {'rows':>7} {'%rows':>6} | {'p50':>5} {'p95':>6} {'p99':>6} {'max':>6} {'mean':>6} | "
          f"{'%TOKENS':>8} {'%ATTN(L^2)':>10} | {'%>8192':>7} {'%>4096':>7} {'%>2048':>7}")
    print("-" * 120)
    for label, lens, total in srcs:
        mean = statistics.mean(lens)
        share_tok = 100 * mean * total / tok_tot
        share_l2 = 100 * (sum(x * x for x in lens) / len(lens)) * total / l2_tot
        o8 = 100 * sum(1 for x in lens if x > 8192) / len(lens)
        o4 = 100 * sum(1 for x in lens if x > 4096) / len(lens)
        o2 = 100 * sum(1 for x in lens if x > 2048) / len(lens)
        print(f"{label:10} {total:>7} {100*total/rows_tot:>5.1f}% | {pct(lens,50):>5} {pct(lens,95):>6} "
              f"{pct(lens,99):>6} {max(lens):>6} {mean:>6.0f} | {share_tok:>7.1f}% {share_l2:>9.1f}% | "
              f"{o8:>6.1f}% {o4:>6.1f}% {o2:>6.1f}%")

    # Cap sensitivity over the WHOLE blend (token-weighted): if we truncated at cap,
    # what fraction of total *tokens* (≈ time) is above the cap (i.e. saved)?
    all_lens = []
    for label, lens, total in srcs:
        # replicate sampled lens weighted to population by repeating proportionally
        reps = max(1, round(total / len(lens)))
        all_lens.extend(lens * reps)
    print("\nCap sensitivity over the blend (token-weighted = ≈ training-time saved):")
    grand = sum(all_lens)
    for cap in CAPS:
        saved = sum(x - cap for x in all_lens if x > cap)
        rows_cut = 100 * sum(1 for x in all_lens if x > cap) / len(all_lens)
        # attention saved (L^2 above cap, crude: x^2 - cap^2 for x>cap)
        attn_saved = sum(x * x - cap * cap for x in all_lens if x > cap)
        attn_grand = sum(x * x for x in all_lens)
        print(f"  cap={cap:>5}: rows_truncated={rows_cut:>5.1f}%  tokens_saved={100*saved/grand:>5.1f}%  "
              f"attn_saved={100*attn_saved/attn_grand:>5.1f}%")


if __name__ == "__main__":
    main()
