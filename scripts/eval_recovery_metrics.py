#!/usr/bin/env python3
"""
Recovery diagnostic over BFCL multi-turn result JSONs.

Leading indicators that move FAST (before full BFCL scoring) and localize the
error-blind-perseveration failure (see docs/research/error_correction_research_plan.md):
  - identical-repeat loop rate (post-error call == the call that just errored)  [target down]
  - post-error corrective-call rate                                            [should stay high]
  - post-error edit ratio (corrective call differs from failing call)          [target up]
  - mean steps-per-turn                                                        [target down]
  - prose rate (guardrail; must not balloon)

Usage:
  python eval_recovery_metrics.py RESULT.json [RESULT.json ...]
A RESULT.json is a BFCL `..._result.json` (one trajectory per line, with inference_log).
"""
import json, re, sys


def is_call(s):
    s = (s or "").strip()
    return s.startswith("[") and "(" in s and s.endswith("]")


def err_in_tools(step):
    return any(
        isinstance(m, dict) and m.get("role") == "tool" and "error" in (m.get("content") or "").lower()
        for m in step
    )


def assistant_of(step):
    for m in step:
        if isinstance(m, dict) and m.get("role") == "assistant":
            return m.get("content")
    return ""


def analyze(path):
    rows = [json.loads(l) for l in open(path)]
    steps = calls = prose = empty = 0
    pe_total = pe_call = loop = 0
    n_turns = total_steps_in_turns = 0
    errtraj = recov = 0
    for r in rows:
        log = r.get("inference_log")
        if not log:
            continue
        tr_err = tr_rec = False
        for turn in log:
            if not isinstance(turn, dict):
                continue
            ks = sorted([k for k in turn if k.startswith("step_")], key=lambda x: int(x.split("_")[1]))
            if not ks:
                continue
            n_turns += 1
            total_steps_in_turns += len(ks)
            seq = [turn[k] for k in ks]
            for i, st in enumerate(seq):
                if not isinstance(st, list):
                    continue
                a = (assistant_of(st) or "").strip()
                steps += 1
                if a == "":
                    empty += 1
                elif is_call(a):
                    calls += 1
                else:
                    prose += 1
                if err_in_tools(st) and i + 1 < len(seq):
                    nxt = (assistant_of(seq[i + 1]) or "").strip()
                    pe_total += 1
                    if is_call(nxt):
                        pe_call += 1
                        tr_rec = True
                        if nxt == a:
                            loop += 1
                    tr_err = True
        errtraj += tr_err
        recov += tr_rec
    n = len(rows)

    def pct(a, b):
        return 100 * a / b if b else 0.0

    return {
        "file": path.split("/")[-1],
        "trajectories": n,
        "loop_rate_%": round(pct(loop, pe_call), 1),          # KEY metric
        "post_error_corrective_%": round(pct(pe_call, pe_total), 1),
        "post_error_edit_%": round(pct(pe_call - loop, pe_call), 1),
        "prose_%": round(pct(prose, steps), 1),
        "empty_%": round(pct(empty, steps), 1),
        "mean_steps_per_turn": round(total_steps_in_turns / n_turns, 2) if n_turns else 0,
        "traj_hit_error": errtraj,
        "traj_recovered": recov,
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    out = [analyze(p) for p in sys.argv[1:]]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
