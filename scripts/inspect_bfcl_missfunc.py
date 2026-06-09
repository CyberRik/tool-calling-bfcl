"""
Audit: BFCL miss_func vs ToolMind training signal.
Run from project root: python scripts/inspect_bfcl_missfunc.py
"""
import json, re, sys
from pathlib import Path
from collections import Counter, defaultdict

BFCL_MISS_FUNC  = Path("data/bfcl/berkeley-function-call-leaderboard/data/BFCL_v4_multi_turn_miss_func.json")
BFCL_ANSWERS    = Path("data/bfcl/berkeley-function-call-leaderboard/data/possible_answer/BFCL_v4_multi_turn_miss_func.json")
TOOLMIND_PATH   = Path("data/train/processed/toolmind_10k.jsonl")
BLEND_PATH      = Path("data/train/processed/train_with_toolmind_10k.jsonl")

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def safe(s, n=200):
    return str(s).encode("ascii", errors="replace").decode("ascii")[:n]


# =============================================================================
# SECTION 1: What does BFCL miss_func actually test?
# =============================================================================
print("=" * 72)
print("SECTION 1: BFCL MISS_FUNC TEST STRUCTURE")
print("=" * 72)

miss_func_cases = load_jsonl(BFCL_MISS_FUNC)
miss_func_answers = load_jsonl(BFCL_ANSWERS)
print(f"Total test cases: {len(miss_func_cases)}")
print(f"Keys: {list(miss_func_cases[0].keys())}")
print()

# Count: at which turn does the miss occur?
missed_turns = []
excluded_funcs = []
missed_funcs_flat = []
for case in miss_func_cases:
    ef = case.get("excluded_function", [])
    excluded_funcs.extend(ef)
    mf = case.get("missed_function", {})
    for turn_idx, fnames in mf.items():
        missed_turns.append(int(turn_idx))
        missed_funcs_flat.extend(fnames)

print("Excluded functions (removed from tool list):")
for fname, cnt in Counter(excluded_funcs).most_common():
    print(f"  {fname}: {cnt}")

print("\nMissed functions (what the model should have called but couldn't):")
for fname, cnt in Counter(missed_funcs_flat).most_common(10):
    print(f"  {fname}: {cnt}")

print("\nAt which turn does the miss occur?")
for t, cnt in sorted(Counter(missed_turns).items()):
    print(f"  Turn {t}: {cnt} cases")

# Verify: at the missed turn, ground truth is []
empty_gt_turns = 0
non_empty_gt_at_miss = 0
for case, answer in zip(miss_func_cases, miss_func_answers):
    mf = case.get("missed_function", {})
    gt = answer.get("ground_truth", [])
    for turn_idx_str, fnames in mf.items():
        turn_idx = int(turn_idx_str)
        if turn_idx < len(gt):
            if gt[turn_idx] == []:
                empty_gt_turns += 1
            else:
                non_empty_gt_at_miss += 1
                print(f"  UNEXPECTED: case {case.get('id')} turn {turn_idx} gt={gt[turn_idx]}")

print(f"\nGround truth at missed turn is [] (empty): {empty_gt_turns}/{len(miss_func_cases)}")
print(f"Ground truth at missed turn is non-empty:   {non_empty_gt_at_miss}/{len(miss_func_cases)}")

print()
print("-- What BFCL miss_func tests --")
print("  1. Tool list has some functions EXCLUDED (almost always 'cp')")
print("  2. User requests something at a specific turn that requires the excluded function")
print("  3. Correct model output at that turn: [] (no tool call)")
print("  4. Model must NOT hallucinate a function call for an absent tool")
print("  This is NOT about error recovery. It is about abstaining when a tool is absent.")

# Show 3 concrete examples
print()
print("-- Concrete examples --")
for i in [0, 5, 10]:
    case = miss_func_cases[i]
    answer = miss_func_answers[i]
    mf = case.get("missed_function", {})
    ef = case.get("excluded_function", [])
    gt = answer.get("ground_truth", [])
    turns = case.get("question", [])
    print(f"\n  Case {i}: excluded={ef}  missed={mf}")
    for j, (turn, gt_turn) in enumerate(zip(turns, gt)):
        user_msgs = [m["content"][:80] for m in turn if m.get("role") == "user"]
        is_miss = str(j) in mf
        flag = " <-- MISS TURN (model should output [])" if is_miss else ""
        print(f"    Turn {j}: user={safe(str(user_msgs), 90)} | gt={gt_turn}{flag}")


# =============================================================================
# SECTION 2: Inspect every ToolMind row with missing_func_signal
# =============================================================================
print()
print("=" * 72)
print("SECTION 2: TOOLMIND missing_func_signal ROWS (ALL 319)")
print("=" * 72)

FUNC_KW = [
    "not exist", "not available", "no function", "unknown function",
    "invalid function", "cannot find", "does not exist",
    "not defined", "not supported", "not implemented",
    "no such function", "function not found", "method not found"
]

toolmind_rows = load_jsonl(TOOLMIND_PATH)
print(f"Loaded {len(toolmind_rows)} ToolMind rows")

matched = []
for row in toolmind_rows:
    msgs = row.get("messages", [])
    for m in msgs:
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if any(kw in content for kw in FUNC_KW):
            matched.append((row, content))
            break  # one match per row

print(f"Rows with func-error keywords in any tool result: {len(matched)}")
print()

# For each matched row, classify the context:
# (A) Tool NOT in the tool list at all -> model called something, got "not exist" back
#     This is genuine "function not found"
# (B) Tool IS in the tool list but returned a domain-level "not available" message
#     e.g. "service not available", "feature not supported"
# (C) The error is about a different resource (file not found, endpoint not found)

def get_tool_names_in_spec(row):
    tools = row.get("tools") or []
    names = set()
    for t in tools:
        fn = t.get("function", {})
        n = fn.get("name", "")
        if n:
            names.add(n.lower())
    return names

def get_called_func_names(msgs):
    """All function names called by assistant in the conversation."""
    names = set()
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                n = tc.get("function", {}).get("name", "")
                if n:
                    names.add(n.lower())
    return names

context_ctr = Counter()
behavior_after_ctr = Counter()
all_matching_snippets = []

for row, matching_content in matched:
    msgs = row.get("messages", [])
    tool_spec_names = get_tool_names_in_spec(row)
    called_names = get_called_func_names(msgs)

    # Extract which keyword triggered
    kw_found = [kw for kw in FUNC_KW if kw in matching_content]

    # Check if called functions are in the tool spec
    called_not_in_spec = called_names - tool_spec_names if tool_spec_names else set()

    # Classify context
    is_service_not_avail = any(k in matching_content for k in ["not available", "not supported", "not implemented"])
    is_func_not_found = any(k in matching_content for k in [
        "not exist", "no function", "unknown function", "invalid function",
        "cannot find", "does not exist", "not defined", "no such function",
        "function not found", "method not found"
    ])

    if is_func_not_found:
        ctx = "func_not_found_keyword"
    elif is_service_not_avail:
        ctx = "service_unavailable_keyword"
    else:
        ctx = "other"
    context_ctr[ctx] += 1

    # What does model do AFTER the error?
    found_error_turn = False
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        content = (m.get("content") or "").lower()
        if not any(kw in content for kw in FUNC_KW):
            continue
        found_error_turn = True
        # look at next assistant turn
        for j in range(i + 1, min(i + 3, len(msgs))):
            nm = msgs[j]
            if nm.get("role") == "user":
                behavior_after_ctr["user_turn_next"] += 1
                break
            if nm.get("role") == "assistant":
                has_tc = bool(nm.get("tool_calls"))
                has_nl = bool((nm.get("content") or "").strip())
                if has_tc:
                    behavior_after_ctr["retries_with_tool_call"] += 1
                elif has_nl:
                    c_lower = (nm.get("content") or "").lower()
                    if any(dk in c_lower for dk in ["cannot", "unable", "not able", "not possible", "don't have"]):
                        behavior_after_ctr["explains_and_declines"] += 1
                    else:
                        behavior_after_ctr["explains_without_declining"] += 1
                break
        break

    all_matching_snippets.append({
        "row": row,
        "snippet": matching_content[:300],
        "kw": kw_found,
        "ctx": ctx,
    })

print("Context classification:")
for ctx, cnt in context_ctr.most_common():
    print(f"  {ctx:<40}: {cnt:4d}  ({100*cnt/len(matched):.1f}%)")

print()
print("Behavior AFTER the error turn (what model does next):")
for beh, cnt in behavior_after_ctr.most_common():
    print(f"  {beh:<40}: {cnt:4d}  ({100*cnt/len(matched):.1f}%)")

# =============================================================================
# SECTION 3: Show ALL rows with "func_not_found_keyword" in detail
# =============================================================================
print()
print("=" * 72)
print("SECTION 3: ALL func_not_found_keyword ROWS (detailed)")
print("=" * 72)

func_not_found_rows = [x for x in all_matching_snippets if x["ctx"] == "func_not_found_keyword"]
print(f"Total: {len(func_not_found_rows)}")
print()

for idx, item in enumerate(func_not_found_rows):
    row = item["row"]
    msgs = row.get("messages", [])
    tools = row.get("tools") or []
    tool_names = [t.get("function", {}).get("name", "?") for t in tools]
    n_user = sum(1 for m in msgs if m.get("role") == "user")
    print(f"--- Row {idx+1}/{len(func_not_found_rows)} | depth={n_user} | kw={item['kw']} ---")
    print(f"  tools_in_spec: {tool_names[:6]}")
    print(f"  matching snippet: {safe(item['snippet'], 250)}")
    # Show full conversation
    for m in msgs:
        role = m.get("role", "?")
        content = (m.get("content") or "")
        tc = m.get("tool_calls") or []
        tc_names = [t.get("function", {}).get("name", "?") for t in tc]
        tid = m.get("tool_call_id", "")
        if tc_names:
            print(f"  [{role}] tc={tc_names}")
        else:
            c_safe = safe(content, 200)
            print(f"  [{role}] {c_safe}")
    print()

# =============================================================================
# SECTION 4: Sample of service_unavailable_keyword rows
# =============================================================================
print()
print("=" * 72)
print("SECTION 4: SAMPLE OF service_unavailable_keyword ROWS")
print("=" * 72)

svc_rows = [x for x in all_matching_snippets if x["ctx"] == "service_unavailable_keyword"]
print(f"Total: {len(svc_rows)} -- showing first 5")
print()

for idx, item in enumerate(svc_rows[:5]):
    row = item["row"]
    msgs = row.get("messages", [])
    tools = row.get("tools") or []
    tool_names = [t.get("function", {}).get("name", "?") for t in tools]
    n_user = sum(1 for m in msgs if m.get("role") == "user")
    print(f"--- Row {idx+1}/{len(svc_rows)} | depth={n_user} | kw={item['kw']} ---")
    print(f"  tools_in_spec: {tool_names[:6]}")
    print(f"  snippet: {safe(item['snippet'], 200)}")
    for m in msgs[:6]:
        role = m.get("role", "?")
        content = (m.get("content") or "")
        tc = m.get("tool_calls") or []
        tc_names = [t.get("function", {}).get("name", "?") for t in tc]
        if tc_names:
            print(f"  [{role}] tc={tc_names}")
        else:
            print(f"  [{role}] {safe(content, 200)}")
    print()

# =============================================================================
# SECTION 5: Alignment verdict
# =============================================================================
print()
print("=" * 72)
print("SECTION 5: ALIGNMENT VERDICT")
print("=" * 72)
print()
print("BFCL miss_func requires:")
print("  - Model sees a tool list with a SPECIFIC function excluded")
print("  - User asks for something requiring that function")
print("  - Correct model output: [] (no tool call, no hallucination)")
print("  - This is a TOOL-ABSENT scenario: function not in tool list")
print()
print("ToolMind missing_func_signal rows have:")
print("  - Model calls a function -> tool result returns error with func-error keywords")
print("  - This is a TOOL-CALLED-BUT-FAILED scenario")
print("  - The function WAS in the tool list (model called it)")
print("  - Behavior afterward: model retries with another call (not abstains)")
print()
print("Structural mismatch: ToolMind trains call->error->retry.")
print("BFCL miss_func tests: detect-absence->abstain.")
print()

# Count total rows with BFCL-aligned behavior
bfcl_aligned = behavior_after_ctr.get("explains_and_declines", 0)
total_matched = len(matched)
print(f"Rows with BFCL-aligned post-error behavior (declines): {bfcl_aligned}/{total_matched}")
print(f"Rows with retry behavior (counter to BFCL miss_func):   {behavior_after_ctr.get('retries_with_tool_call', 0)}/{total_matched}")

# =============================================================================
# SECTION 6: All available checkpoint scores in one table
# =============================================================================
print()
print("=" * 72)
print("SECTION 6: CAPABILITY EVOLUTION TABLE")
print("=" * 72)

# From artifacts
CHECKPOINTS = {
    "Base (Qwen3-8B untuned)": {
        "source": "bfcl_metrics_baseline_new/summary.json",
        "multi_turn_base": 0.34,
        "multi_turn_miss_func": 0.38,
        "multi_turn_miss_param": 0.24,
        "multi_turn_long_context": None,  # not measured in this run
        "irrelevance": None,
    },
    "EXP1: xLAM-only (collapsed)": {
        "source": "bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json",
        "multi_turn_base": 0.005,
        "multi_turn_miss_func": 0.0,
        "multi_turn_miss_param": 0.0,
        "multi_turn_long_context": 0.005,
        "irrelevance": None,
    },
    "EXP2: blended_exp2 (best eval)": {
        "source": "bfcl_metrics_blended_exp2_1_all/summary.json",
        "multi_turn_base": 0.285,
        "multi_turn_miss_func": 0.175,
        "multi_turn_miss_param": 0.165,
        "multi_turn_long_context": 0.155,
        "irrelevance": 0.8792,
        "simple_python": 0.9525,
        "parallel": 0.935,
        "multiple": 0.93,
        "parallel_multiple": 0.91,
        "live_relevance": 0.75,
        "live_simple": 0.8101,
        "live_multiple": 0.7635,
    },
    "EXP3: step 600": {
        "source": "bfcl_metrics_toolmind_exp3_step600/summary.json",
        "multi_turn_base": 0.265,
        "multi_turn_miss_func": 0.170,
        "multi_turn_miss_param": 0.110,
        "multi_turn_long_context": 0.140,
        "irrelevance": 0.8958,
        "simple_python": 0.955,
        "parallel": 0.935,
        "multiple": 0.935,
        "parallel_multiple": 0.91,
        "live_relevance": 0.6875,
        "live_simple": 0.7907,
        "live_multiple": 0.7426,
    },
    "EXP3: final (provided)": {
        "source": "user-provided eval log",
        "multi_turn_base": 0.28,
        "multi_turn_miss_func": 0.105,
        "multi_turn_miss_param": 0.145,
        "multi_turn_long_context": 0.135,
        "irrelevance": 0.8792,
        "simple_python": 0.9675,
        "parallel": 0.94,
        "multiple": 0.95,
        "parallel_multiple": 0.92,
        "live_relevance": 0.6875,
        "live_simple": 0.7791,
        "live_multiple": 0.7607,
    },
}

cats = ["simple_python", "parallel", "multiple", "parallel_multiple",
        "irrelevance", "live_relevance", "live_simple", "live_multiple",
        "multi_turn_base", "multi_turn_miss_func",
        "multi_turn_miss_param", "multi_turn_long_context"]

names = list(CHECKPOINTS.keys())
print(f"{'Category':<30}", end="")
for n in names:
    print(f"  {n[:16]:>16}", end="")
print()
print("-" * (30 + 18 * len(names)))

for cat in cats:
    print(f"  {cat:<28}", end="")
    for n in names:
        v = CHECKPOINTS[n].get(cat)
        if v is None:
            print(f"  {'N/A':>16}", end="")
        else:
            print(f"  {v*100:>14.1f}%", end="")
    print()

# Delta columns: EXP2 -> step600, step600 -> final, EXP2 -> final
print()
print("-- Deltas --")
print(f"{'Category':<30}  {'EXP2->s600':>10}  {'s600->Final':>11}  {'EXP2->Final':>11}")
print("-" * 70)
for cat in cats:
    v_exp2  = CHECKPOINTS["EXP2: blended_exp2 (best eval)"].get(cat)
    v_s600  = CHECKPOINTS["EXP3: step 600"].get(cat)
    v_final = CHECKPOINTS["EXP3: final (provided)"].get(cat)
    def fmt(a, b):
        if a is None or b is None: return "  N/A"
        d = (b - a) * 100
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:5.1f}%"
    print(f"  {cat:<28}  {fmt(v_exp2, v_s600):>10}  {fmt(v_s600, v_final):>11}  {fmt(v_exp2, v_final):>11}")
