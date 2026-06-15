"""Recovery-FIRST re-selection from the full ToolMind graphsyn (163k), replacing
the old length/depth-weighted score (scripts/integrate_toolmind.py) that left
~85% of the recovery gold unused and dragged in loopy/give-up poison.

Selection: ALL keep_gold (error->recovered) rows, then fill to --n with the best
keep_deep rows. Excludes loopy / give-up / chatter / trivial entirely. Output is
in the unified {tools, messages} schema (arguments stringified, tool_call_id
synthesised) ready for prepare_exp5_blend.py's turn-aware 8192 cap.

    python scripts/select_toolmind_recovery.py --n 15000
"""
from __future__ import annotations
import json, re, argparse, random, os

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
    if calls > 30 or dup_run >= 3:
        return "cut", 0
    if err_idx and recovered == 0:
        return "cut", 0
    if calls == 0:
        return "cut", 0
    if turns < 2 and calls <= 1:
        return "cut", 0
    if err_idx and recovered > 0:
        return "gold", calls
    if calls >= 4:
        return "deep", calls
    return "shallow", calls


def to_unified(r):
    """Raw graphsyn {conversations|messages, tools} -> {tools, messages} unified."""
    conv = r.get("conversations") or r.get("messages") or []
    out = []
    pending = []
    for idx, t in enumerate(conv):
        role = t.get("role", "")
        m = {"role": role}
        if t.get("content") is not None:
            m["content"] = str(t.get("content"))
        if role == "assistant" and t.get("tool_calls"):
            tcs = []
            for i, tc in enumerate(t["tool_calls"]):
                fn = tc.get("function") or {}
                args = fn.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                tcid = tc.get("id") or f"call_{idx}_{i}"
                tcs.append({"id": tcid, "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": args}})
            m["tool_calls"] = tcs
            pending = [c["id"] for c in tcs]
        elif role == "tool":
            tcid = t.get("tool_call_id") or (pending.pop(0) if pending else f"call_auto_{idx}")
            m["tool_call_id"] = tcid
        if t.get("name"):
            m["name"] = t["name"]
        out.append(m)
    return {"tools": r.get("tools") or [], "messages": out, "source_dataset": "toolmind"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/toolmind/raw/graph_syn_datasets/graphsyn.jsonl")
    ap.add_argument("--out", default="data/train/processed/toolmind_recovery_15k.jsonl")
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gold, deep = [], []
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r.get("conversations") or r.get("messages") or []
            b, calls = classify(msgs)
            if b == "gold":
                gold.append((calls, r))
            elif b == "deep":
                deep.append((calls, r))

    rng = random.Random(args.seed)
    rng.shuffle(gold)
    rng.shuffle(deep)
    # gold first (all of it, capped by n), then fill with deep
    chosen = [r for _, r in gold[:args.n]]
    if len(chosen) < args.n:
        need = args.n - len(chosen)
        chosen += [r for _, r in deep[:need]]
    rng.shuffle(chosen)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as o:
        for r in chosen:
            o.write(json.dumps(to_unified(r), ensure_ascii=False) + "\n")

    manifest = {"input": args.inp, "output": args.out, "n_target": args.n,
                "gold_available": len(gold), "deep_available": len(deep),
                "gold_used": min(len(gold), args.n),
                "deep_used": max(0, len(chosen) - min(len(gold), args.n)),
                "written": len(chosen)}
    with open(args.out + ".manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
