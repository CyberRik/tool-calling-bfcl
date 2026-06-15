"""What does ToolMind actually TEACH? Structural+behavioral profile of the 10k
rows — role shapes, tool-call depth, tool-result format (NL vs dict), error
frequency, and what the assistant does AFTER an error result (recover vs
narrate vs give up). No tokenizer needed; pure JSON structure.

    python scripts/analyze_toolmind_behavior.py data/train/processed/toolmind_10k.jsonl
"""
from __future__ import annotations
import json, re, sys, collections

ERR_PAT = re.compile(r'\b(error|exception|fail|failed|invalid|not found|'
                     r'unauthorized|forbidden|timeout|denied|traceback|'
                     r'cannot|unable|missing required)\b', re.I)


def role_of(m):
    r = m.get("role", "?")
    if r == "assistant" and m.get("tool_calls"):
        return "a*"          # assistant WITH tool call(s)
    return {"user": "u", "assistant": "a", "tool": "t", "system": "s"}.get(r, r[:1])


def n_calls(m):
    return len(m.get("tool_calls") or [])


def content_str(m):
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in c)
    return "" if c is None else str(c)


def main():
    path = sys.argv[1]
    shapes = collections.Counter()
    calls_per_traj = []
    turns_per_traj = []
    tool_results = 0
    tool_results_dictish = 0
    tool_results_err = 0
    has_think = 0
    ends_with = collections.Counter()
    n_tools_defined = []
    # error-recovery: for each tool result that looks like an error, what is the
    # NEXT assistant message? a*(new tool call=RECOVER) / a(text only=NARRATE/GIVEUP)
    err_next = collections.Counter()
    multiturn = 0          # >1 user turn
    n = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            r = json.loads(line)
            msgs = r["messages"]
            n_tools_defined.append(len(r.get("tools") or []))
            seq = [role_of(m) for m in msgs]
            # compress system+first for shape readability
            shapes[" ".join(seq)] += 1
            calls = sum(n_calls(m) for m in msgs)
            calls_per_traj.append(calls)
            turns_per_traj.append(sum(1 for m in msgs if m.get("role") == "user"))
            if sum(1 for m in msgs if m.get("role") == "user") > 1:
                multiturn += 1
            ends_with[seq[-1]] += 1
            traj_think = False
            for i, m in enumerate(msgs):
                cs = content_str(m)
                if m.get("role") == "assistant" and "<think>" in cs:
                    traj_think = True
                if m.get("role") == "tool":
                    tool_results += 1
                    s = cs.strip()
                    if s[:1] in "{[" or '":' in s or "': " in s:
                        tool_results_dictish += 1
                    if ERR_PAT.search(s):
                        tool_results_err += 1
                        # find next assistant
                        for j in range(i + 1, len(msgs)):
                            if msgs[j].get("role") == "assistant":
                                if n_calls(msgs[j]) > 0:
                                    err_next["recover(new tool call)"] += 1
                                elif ERR_PAT.search(content_str(msgs[j])):
                                    err_next["narrate-error(text)"] += 1
                                else:
                                    err_next["other-text"] += 1
                                break
                        else:
                            err_next["no-next-assistant(end)"] += 1
            if traj_think:
                has_think += 1

    def stats(xs):
        xs = sorted(xs)
        m = len(xs)
        return (f"min={xs[0]} p50={xs[m//2]} p90={xs[int(m*0.9)]} "
                f"p99={xs[min(m-1,int(m*0.99))]} max={xs[-1]} mean={sum(xs)/m:.1f}")

    print(f"rows = {n}\n")
    print(f"tool calls / trajectory : {stats(calls_per_traj)}")
    print(f"user turns / trajectory : {stats(turns_per_traj)}  (multi-turn rows: {multiturn} = {100*multiturn/n:.1f}%)")
    print(f"tools defined / row     : {stats(n_tools_defined)}")
    print(f"trajectories w/ <think> : {has_think} = {100*has_think/n:.1f}%\n")

    print(f"tool RESULTS total      : {tool_results}")
    print(f"  dict/JSON-shaped      : {tool_results_dictish} = {100*tool_results_dictish/max(1,tool_results):.1f}%")
    print(f"  error-looking         : {tool_results_err} = {100*tool_results_err/max(1,tool_results):.1f}%\n")

    print("AFTER an error-looking tool result, the next assistant message is:")
    tot = sum(err_next.values()) or 1
    for k, v in err_next.most_common():
        print(f"  {k:28} {v:6}  {100*v/tot:5.1f}%")

    print("\nends-with role:")
    for k, v in ends_with.most_common():
        print(f"  {k:4} {v:6}  {100*v/n:5.1f}%")

    print("\nTop 15 trajectory shapes (role sequence):")
    for shp, c in shapes.most_common(15):
        print(f"  {c:5} {100*c/n:5.1f}%  {shp[:90]}")


if __name__ == "__main__":
    main()
