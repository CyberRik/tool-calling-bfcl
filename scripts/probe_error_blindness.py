#!/usr/bin/env python3
"""
P1/P2 causal probe: is the model error-BLIND, or does its next call respond to the
tool observation? (training-free; see docs/research/error_correction_research_plan.md)

Method: mine looping contexts from a BFCL result JSON (a post-error step whose next
call repeats the failing call). Rebuild the conversation up to that error, then
generate the next call under 4 variants that differ ONLY in the final tool
observation:
  A real-error  | B success | C error+fix-hint | D neutral
Report, per model, how often the next call changes vs variant A, and the exact
loop-reproduction rate. Run for EXP5_1 and (P2) base Qwen3-8B on the same contexts.

GPU required. Run when the box is free (gen + metrics scripts do NOT need GPU).

  python probe_error_blindness.py \
      --model /path/exp5_1_merged \
      --result outputs/na/Qwen_Qwen3-8B/multi_turn/BFCL_v4_multi_turn_base_result.json \
      --n 60 --out probe_exp5_1.json
"""
import argparse, json, re
from collections import Counter


def is_call(s):
    s = (s or "").strip()
    return s.startswith("[") and "(" in s and s.endswith("]")


def mine_loop_contexts(result_path, n):
    """Return list of (messages_up_to_error, failing_call, error_text, available_hint)."""
    rows = [json.loads(l) for l in open(result_path)]
    ctxs = []
    for r in rows:
        log = r.get("inference_log")
        if not log:
            continue
        msgs = []
        for turn in log:
            if isinstance(turn, dict) and "begin_of_turn_query" in turn:
                for m in turn["begin_of_turn_query"]:
                    if m.get("role") in ("system", "user"):
                        msgs.append({"role": m["role"], "content": m["content"]})
                ks = sorted([k for k in turn if k.startswith("step_")], key=lambda x: int(x.split("_")[1]))
                seq = [turn[k] for k in ks]
                for i, st in enumerate(seq):
                    a = next((m["content"] for m in st if isinstance(m, dict) and m.get("role") == "assistant"), "")
                    tools = [m.get("content") for m in st if isinstance(m, dict) and m.get("role") == "tool"]
                    err = next((t for t in tools if "error" in (t or "").lower()), None)
                    # looping: this call errors and the NEXT call is identical
                    if err and is_call(a) and i + 1 < len(seq):
                        nxt = next((m["content"] for m in seq[i + 1] if isinstance(m, dict) and m.get("role") == "assistant"), "")
                        if (nxt or "").strip() == a.strip():
                            ctxs.append({
                                "messages": list(msgs) + [{"role": "assistant", "content": a}],
                                "failing_call": a.strip(),
                                "error": err,
                            })
                    # advance running context
                    if is_call(a):
                        msgs.append({"role": "assistant", "content": a})
                        for t in tools:
                            msgs.append({"role": "tool", "content": t})
                    if len(ctxs) >= n:
                        break
            if len(ctxs) >= n:
                break
        if len(ctxs) >= n:
            break
    return ctxs[:n]


VARIANTS = {
    "A_real_error": lambda err: err,
    "B_success": lambda err: '{"result": "ok"}',
    "C_error_fix_hint": lambda err: err.rstrip("}") + ', "hint": "inspect the error and change the argument"}',
    "D_neutral": lambda err: '{}',
}


def build_prompt(tokenizer, messages, tool_content):
    msgs = list(messages) + [{"role": "tool", "content": tool_content}]
    # normalize tool role -> user wrapper if template lacks tool role support
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        flat = []
        for m in msgs:
            r = "user" if m["role"] == "tool" else m["role"]
            flat.append({"role": r, "content": m["content"]})
        return tokenizer.apply_chat_template(flat, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    ctxs = mine_loop_contexts(args.result, args.n)
    print(f"mined {len(ctxs)} looping contexts")
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=16384)
    sp = SamplingParams(temperature=0.0, max_tokens=256)

    results = {v: [] for v in VARIANTS}
    for v, fn in VARIANTS.items():
        prompts = [build_prompt(tok, c["messages"], fn(c["error"])) for c in ctxs]
        outs = llm.generate(prompts, sp)
        for c, o in zip(ctxs, outs):
            gen = o.outputs[0].text.strip()
            results[v].append({"failing": c["failing_call"], "next": gen,
                               "repeats": gen == c["failing_call"]})

    summary = {}
    for v in VARIANTS:
        rep = sum(x["repeats"] for x in results[v])
        summary[v] = {"repeat_rate_%": round(100 * rep / max(len(results[v]), 1), 1)}
    # observation-sensitivity = how much B/C/D diverge from A
    a_next = [x["next"] for x in results["A_real_error"]]
    for v in ["B_success", "C_error_fix_hint", "D_neutral"]:
        changed = sum(1 for i, x in enumerate(results[v]) if x["next"] != a_next[i])
        summary[v]["changed_vs_A_%"] = round(100 * changed / max(len(a_next), 1), 1)

    out = {"model": args.model, "n": len(ctxs), "summary": summary}
    print(json.dumps(out, indent=2))
    json.dump({"summary": out, "detail": results}, open(args.out, "w"), indent=2)
    print("\nINTERPRETATION:")
    print(" - A repeat_rate high + B/C/D changed_vs_A ~0  => ERROR-BLIND (correction data is the lever)")
    print(" - C changed_vs_A high but A still repeats     => reads obs, can't infer fix from bare error")
    print(" - B changed_vs_A high                          => state-tracking intact; pure error-response failure")


if __name__ == "__main__":
    main()
