"""Stream the FULL Nanbeige/ToolMind graph_syn_datasets (~163k) and bucket every
row with the SAME criteria as scripts/bucket_toolmind.py, to find how much
KEEP/gold signal exists beyond the selected 10k. Structural only (no tokenizer);
length proxied by total content chars (~tokens*4). Writes runtime/toolmind_full_audit.json.

    python scripts/audit_toolmind_full.py
"""
from __future__ import annotations
import json, re, collections, time, os
from datasets import load_dataset

ERR = re.compile(r'\b(error|exception|fail|failed|invalid|not found|unauthorized|'
                 r'forbidden|timeout|denied|traceback|cannot|unable|missing required)\b', re.I)
CAP = 170_000
OUT = "runtime/toolmind_full_audit.json"
LOG = "runtime/toolmind_full_audit.log"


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
        b = "cut_loopy"
    elif err_idx and recovered == 0:
        b = "cut_giveup"
    elif calls == 0:
        b = "cut_chatter"
    elif not multi and calls <= 1:
        b = "cut_trivial_single"
    elif err_idx and recovered > 0:
        b = "keep_gold"
    elif calls >= 4:
        b = "keep_deep"
    else:
        b = "keep_shallow"
    chars = sum(len(cs(m)) for m in msgs)
    return b, calls, turns, chars


def main():
    os.makedirs("runtime", exist_ok=True)
    ds = load_dataset("Nanbeige/ToolMind", split="graph_syn_datasets", streaming=True)
    buckets = collections.Counter()
    # char-length histogram per keep-bucket (proxy: tokens ~ chars/4; 8192 tok ~ 32k chars)
    char_bins = [0, 8000, 16000, 24000, 32000, 48000, 64000, 10**9]  # ~0,2k,4k,6k,8k,12k,16k tok
    gold_chars = []
    keep_chars = []
    t0 = time.monotonic()
    n = 0
    with open(LOG, "w", encoding="utf-8") as lg:
        for r in ds:
            n += 1
            if n > CAP:
                break
            msgs = r.get("conversations") or r.get("messages") or []
            b, calls, turns, chars = classify(msgs)
            buckets[b] += 1
            if b == "keep_gold":
                gold_chars.append(chars)
            if b.startswith("keep"):
                keep_chars.append(chars)
            if n % 10000 == 0:
                el = time.monotonic() - t0
                lg.write(f"{n} rows | {el:.0f}s | {dict(buckets)}\n")
                lg.flush()

    def hist(vals):
        h = collections.Counter()
        for v in vals:
            for i in range(len(char_bins) - 1):
                if char_bins[i] <= v < char_bins[i + 1]:
                    h[f"{char_bins[i]//1000}-{char_bins[i+1]//1000}k"] += 1
                    break
        return dict(h)

    keep = sum(v for k, v in buckets.items() if k.startswith("keep"))
    res = {
        "total_streamed": n - 1 if n > CAP else n,
        "buckets": dict(buckets),
        "keep_total": keep,
        "cut_total": (n if n <= CAP else n - 1) - keep,
        "gold_total": buckets["keep_gold"],
        "gold_under_32k_chars(~8k tok)": sum(1 for c in gold_chars if c < 32000),
        "gold_char_hist": hist(gold_chars),
        "keep_char_hist": hist(keep_chars),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
