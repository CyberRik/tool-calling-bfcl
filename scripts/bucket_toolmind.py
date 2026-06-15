"""Bucket ToolMind rows into KEEP (deep recovery signal) vs CUT candidates
(degenerate loops / pure give-up / no-tool chatter). Defines concrete,
counted cut criteria for the dataset-mix decision.
"""
from __future__ import annotations
import json, re, sys, collections
ERR = re.compile(r'\b(error|exception|fail|failed|invalid|not found|unauthorized|'
                 r'forbidden|timeout|denied|traceback|cannot|unable|missing required)\b', re.I)
def cs(m):
    c = m.get("content"); return c if isinstance(c, str) else (" ".join(map(str,c)) if isinstance(c,list) else ("" if c is None else str(c)))

def main():
    path = sys.argv[1]
    buckets = collections.Counter()
    examples = {}
    n = 0
    loop_calls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            n += 1
            msgs = json.loads(line)["messages"]
            calls = sum(len(m.get("tool_calls") or []) for m in msgs)
            turns = sum(1 for m in msgs if m.get("role")=="user")
            asst_calls = [m for m in msgs if m.get("role")=="assistant" and m.get("tool_calls")]
            # error/recovery per row
            err_idx = [i for i,m in enumerate(msgs) if m.get("role")=="tool" and ERR.search(cs(m))]
            recovered = 0
            for i in err_idx:
                nxt = next((msgs[j] for j in range(i+1,len(msgs)) if msgs[j].get("role")=="assistant"), None)
                if nxt and nxt.get("tool_calls"): recovered += 1
            has_err = len(err_idx) > 0
            # detect repeated identical consecutive calls (degenerate loop)
            sigs = []
            for m in msgs:
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function", tc)
                    sigs.append((fn.get("name"), str(fn.get("arguments"))))
            dup_run = max((sum(1 for _ in g) for g in _runs(sigs)), default=0)

            # ---- classify (priority order) ----
            if calls > 30 or dup_run >= 3:
                b = "CUT: degenerate/loopy (calls>30 or >=3 identical repeats)"
            elif has_err and recovered == 0:
                b = "CUT: error never recovered (pure give-up)"
            elif calls == 0:
                b = "CUT: no tool call at all (pure chatter)"
            elif has_err and recovered > 0:
                b = "KEEP: teaches error-RECOVERY (gold)"
            elif calls >= 4:
                b = "KEEP: deep multi-call (no error)"
            else:
                b = "KEEP: shallow multi-turn (2-3 calls)"
            buckets[b] += 1
            if b not in examples and b.startswith("CUT"):
                examples[b] = (calls, turns, dup_run, len(err_idx), recovered)
            if dup_run >= 3: loop_calls.append(calls)

    print(f"rows = {n}\n")
    cut = sum(v for k,v in buckets.items() if k.startswith("CUT"))
    keep = n - cut
    for k,v in sorted(buckets.items(), key=lambda x:-x[1]):
        print(f"  {v:6} {100*v/n:5.1f}%  {k}")
    print(f"\n  => KEEP {keep} ({100*keep/n:.1f}%) | CUT {cut} ({100*cut/n:.1f}%)")

def _runs(seq):
    if not seq: return
    cur=[seq[0]]
    for x in seq[1:]:
        if x==cur[-1]: cur.append(x)
        else: yield cur; cur=[x]
    yield cur

if __name__=="__main__":
    main()
