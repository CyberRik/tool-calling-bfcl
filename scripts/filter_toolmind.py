"""Prune ToolMind: drop the two failure-mode buckets identified in
docs/research/dataset_mix_v2.md — degenerate/loopy rows and "error never
recovered" (give-up) rows — keeping the deep + recovery-bearing signal.

    python scripts/filter_toolmind.py \
        --in  data/train/processed/toolmind_10k.jsonl \
        --out data/train/processed/toolmind_7k5.jsonl

Writes <out> plus <out>.manifest.json describing what was dropped. Criteria
match scripts/bucket_toolmind.py exactly. Use --keep-gold-2x to also emit the
error-recovery rows a second time (oversample) into <out>.
"""
from __future__ import annotations
import argparse, json, re, collections
ERR = re.compile(r'\b(error|exception|fail|failed|invalid|not found|unauthorized|'
                 r'forbidden|timeout|denied|traceback|cannot|unable|missing required)\b', re.I)


def cs(m):
    c = m.get("content")
    return c if isinstance(c, str) else (" ".join(map(str, c)) if isinstance(c, list)
                                         else ("" if c is None else str(c)))


def _runs(seq):
    if not seq:
        return
    cur = [seq[0]]
    for x in seq[1:]:
        if x == cur[-1]:
            cur.append(x)
        else:
            yield cur
            cur = [x]
    yield cur


def classify(msgs):
    calls = sum(len(m.get("tool_calls") or []) for m in msgs)
    err_idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool" and ERR.search(cs(m))]
    recovered = 0
    for i in err_idx:
        nxt = next((msgs[j] for j in range(i + 1, len(msgs)) if msgs[j].get("role") == "assistant"), None)
        if nxt and nxt.get("tool_calls"):
            recovered += 1
    sigs = []
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", tc)
            sigs.append((fn.get("name"), str(fn.get("arguments"))))
    dup_run = max((len(g) for g in _runs(sigs)), default=0)
    if calls > 30 or dup_run >= 3:
        return "cut_loopy"
    if err_idx and recovered == 0:
        return "cut_giveup"
    if calls == 0:
        return "cut_chatter"
    if err_idx and recovered > 0:
        return "keep_gold"
    return "keep_other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-gold-2x", action="store_true",
                    help="also write error-recovery (gold) rows a 2nd time (oversample)")
    args = ap.parse_args()

    counts = collections.Counter()
    kept = gold = 0
    with open(args.inp, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cls = classify(r["messages"])
            counts[cls] += 1
            if cls.startswith("cut_"):
                continue
            out.write(line if line.endswith("\n") else line + "\n")
            kept += 1
            if cls == "keep_gold":
                gold += 1
                if args.keep_gold_2x:
                    out.write(line if line.endswith("\n") else line + "\n")
                    kept += 1

    manifest = {"input": args.inp, "output": args.out, "rows_in": sum(counts.values()),
                "rows_out": kept, "gold_oversampled": bool(args.keep_gold_2x),
                "buckets": dict(counts)}
    with open(args.out + ".manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
