import json, re, sys
ERR = re.compile(r'\b(error|exception|fail|failed|invalid|not found|unauthorized|'
                 r'forbidden|timeout|denied|traceback|cannot|unable|missing required)\b', re.I)
def cs(m):
    c = m.get("content")
    return c if isinstance(c, str) else (" ".join(str(p) for p in c) if isinstance(c, list) else str(c))
want_recover = int(sys.argv[2]) if len(sys.argv) > 2 else 2
want_narrate = int(sys.argv[3]) if len(sys.argv) > 3 else 2
rec, nar = 0, 0
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        msgs = json.loads(line)["messages"]
        for i, m in enumerate(msgs):
            if m.get("role") != "tool": continue
            s = (cs(m) or "").strip()
            if not ERR.search(s): continue
            nxt = next((msgs[j] for j in range(i+1, len(msgs)) if msgs[j].get("role")=="assistant"), None)
            if not nxt: continue
            is_rec = bool(nxt.get("tool_calls"))
            if is_rec and rec < want_recover:
                rec += 1; tag = "RECOVER"
            elif not is_rec and nar < want_narrate:
                nar += 1; tag = "NARRATE/TEXT"
            else:
                continue
            print(f"\n===== {tag} =====")
            print(f"[errored tool result]: {s[:400]}")
            nc = nxt.get("content"); nc = cs(nxt)
            print(f"[next assistant text]: {(nc or '')[:500]}")
            if nxt.get("tool_calls"):
                for tc in nxt["tool_calls"][:3]:
                    fn = tc.get("function", tc)
                    print(f"[next assistant CALL]: {fn.get('name')}({str(fn.get('arguments'))[:200]})")
        if rec >= want_recover and nar >= want_narrate: break
