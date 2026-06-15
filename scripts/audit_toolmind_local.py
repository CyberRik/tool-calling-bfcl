"""Audit the FULL local graphsyn.jsonl (~163k) with the SAME bucket criteria as
scripts/bucket_toolmind.py. Answers: how much KEEP/gold signal exists beyond the
selected 10k, and (on a sample) the real token-length distribution of gold rows
so we know how many fit under 8192. Writes runtime/toolmind_full_audit.json.

    python scripts/audit_toolmind_local.py [path] [--tok-sample N] [--model Qwen/Qwen3-8B]
"""
from __future__ import annotations
import json, re, collections, time, argparse, random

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
    turns = sum(1 for m in msgs if m.get("role") == "user")
    err_idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool" and ERR.search(cs(m))]
    recovered = sum(1 for i in err_idx
                    if next((msgs[j] for j in range(i + 1, len(msgs))
                             if msgs[j].get("role") == "assistant"), {}).get("tool_calls"))
    sigs = []
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", tc)
            sigs.append((fn.get("name"), str(fn.get("arguments"))))
    dup_run = max((len(g) for g in _runs(sigs)), default=0)
    multi = turns >= 2
    if calls > 30 or dup_run >= 3:
        return "cut_loopy", calls
    if err_idx and recovered == 0:
        return "cut_giveup", calls
    if calls == 0:
        return "cut_chatter", calls
    if not multi and calls <= 1:
        return "cut_trivial_single", calls
    if err_idx and recovered > 0:
        return "keep_gold", calls
    if calls >= 4:
        return "keep_deep", calls
    return "keep_shallow", calls


def pct(xs, p):
    xs = sorted(xs); k = max(0, min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1)))))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="data/toolmind/raw/graph_syn_datasets/graphsyn.jsonl")
    ap.add_argument("--tok-sample", type=int, default=3000)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    buckets = collections.Counter()
    gold_idx_for_tok = []   # (line_no) reservoir of gold rows to tokenize
    t0 = time.monotonic()
    n = 0
    rng = random.Random(0)
    gold_rows_sample = []   # store raw rows for tokenization (reservoir, cap)

    with open(args.path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            r = json.loads(line)
            msgs = r.get("conversations") or r.get("messages") or []
            b, calls = classify(msgs)
            buckets[b] += 1
            if b == "keep_gold" and len(gold_rows_sample) < args.tok_sample:
                gold_rows_sample.append(r)

    keep = sum(v for k, v in buckets.items() if k.startswith("keep"))
    res = {
        "path": args.path,
        "total_rows": n,
        "buckets": dict(buckets),
        "keep_total": keep, "keep_pct": round(100 * keep / n, 1),
        "cut_total": n - keep, "cut_pct": round(100 * (n - keep) / n, 1),
        "gold_total": buckets["keep_gold"], "gold_pct": round(100 * buckets["keep_gold"] / n, 1),
        "elapsed_struct_s": round(time.monotonic() - t0, 1),
    }

    # Real token lengths on the gold sample (so we know how many gold fit <=8192).
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        lens = []
        for r in gold_rows_sample:
            msgs = r.get("conversations") or r.get("messages") or []
            # normalize tool_call arguments to str for template safety
            for m in msgs:
                for c in (m.get("tool_calls") or []):
                    fn = c.get("function", c)
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
            try:
                text = tok.apply_chat_template(msgs, tools=r.get("tools") or None,
                    tokenize=False, add_generation_prompt=False, enable_thinking=False)
                lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
            except Exception:
                continue
        if lens:
            res["gold_token_sample"] = {
                "n": len(lens), "p50": pct(lens, 50), "p90": pct(lens, 90),
                "p95": pct(lens, 95), "p99": pct(lens, 99), "max": max(lens),
                "mean": round(sum(lens) / len(lens)),
                "pct_le_8192": round(100 * sum(1 for x in lens if x <= 8192) / len(lens), 1),
                "pct_le_4096": round(100 * sum(1 for x in lens if x <= 4096) / len(lens), 1),
            }
    except Exception as e:
        res["gold_token_sample_error"] = str(e)

    import os
    os.makedirs("runtime", exist_ok=True)
    with open("runtime/toolmind_full_audit.json", "w", encoding="utf-8") as fo:
        json.dump(res, fo, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
