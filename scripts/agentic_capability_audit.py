"""
Agentic Capability Audit of train_with_toolmind_10k.jsonl
Measures: capability coverage, action horizon, TauBench gaps, redesign proposal.
Run from project root: python scripts/agentic_capability_audit.py
"""

import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Force UTF-8 output on Windows consoles / redirected files
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_PATH = Path("data/train/processed/train_with_toolmind_10k.jsonl")
TOOLMIND_PATH = Path("data/train/processed/toolmind_10k.jsonl")

# ────────────────────────────────────────────────────────────────────────────────
# Loader
# ────────────────────────────────────────────────────────────────────────────────

def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ────────────────────────────────────────────────────────────────────────────────
# Structural helpers
# ────────────────────────────────────────────────────────────────────────────────

def has_tool_call(msg):
    return bool(msg.get("tool_calls"))

def get_tc_list(msg):
    return msg.get("tool_calls") or []

def get_func_names(msg):
    return [t.get("function", {}).get("name", "") for t in get_tc_list(msg)]

def get_tc_args(msg):
    """Return list of parsed arg dicts for all tool calls in the message."""
    out = []
    for t in get_tc_list(msg):
        raw = t.get("function", {}).get("arguments", "{}")
        try:
            out.append(json.loads(raw) if isinstance(raw, str) else raw)
        except Exception:
            out.append({})
    return out

def all_tool_results(msgs):
    return [m for m in msgs if m.get("role") == "tool"]

def all_assistant_turns(msgs):
    return [m for m in msgs if m.get("role") == "assistant"]

def is_nl_assistant(msg):
    if msg.get("role") != "assistant":
        return False
    content = (msg.get("content") or "").strip()
    return bool(content) and not has_tool_call(msg)

def total_tool_calls(msgs):
    return sum(len(get_tc_list(m)) for m in msgs if m.get("role") == "assistant")

def assistant_decision_points(msgs):
    """Number of assistant turns (each is a decision: what to do next)."""
    return sum(1 for m in msgs if m.get("role") == "assistant")

def action_chain_length(msgs):
    """Max consecutive assistant+tool turns without a user turn."""
    max_chain = 0
    cur = 0
    for m in msgs:
        role = m.get("role")
        if role in ("assistant", "tool"):
            cur += 1
            max_chain = max(max_chain, cur)
        elif role == "user":
            cur = 0
    return max_chain

def content_lower(msg):
    return (msg.get("content") or "").lower()

def contains_any(text, kws):
    return any(kw in text for kw in kws)

def tool_names_in_conv(msgs):
    names = set()
    for m in msgs:
        if m.get("role") == "assistant":
            names.update(get_func_names(m))
    return names

def available_tool_names(row):
    tools = row.get("tools") or []
    names = set()
    for t in tools:
        fn = t.get("function", {}) if "function" in t else t
        names.add(fn.get("name", ""))
    return names

def has_think_token(msg):
    content = msg.get("content") or ""
    return "<think>" in content or "</think>" in content


# ────────────────────────────────────────────────────────────────────────────────
# SECTION 1: Agentic Capability Detectors
# ────────────────────────────────────────────────────────────────────────────────

# 1. Planning: assistant produces structured plan / numbered steps before acting
PLAN_KW = [
    "step 1", "step 2", "first, i will", "first, let me",
    "here is my plan", "i'll start by", "i will first",
    "my approach", "plan:", "let me break", "i'll need to",
    "here's what i'll do", "here is what i'll do",
    "to accomplish this", "to complete this",
]

def cap_planning(msgs):
    for m in msgs:
        if m.get("role") == "assistant" and is_nl_assistant(m):
            c = content_lower(m)
            if contains_any(c, PLAN_KW):
                return True
    return False


# 2. State tracking: assistant references earlier tool results by value
STATE_KW = [
    "based on the previous", "from the earlier", "the result from",
    "as retrieved", "the data shows", "according to the results",
    "from step", "as obtained", "the retrieved", "previously fetched",
    "as returned", "the response shows", "using the id",
    "the tool returned", "from the last call", "as shown above",
]

def cap_state_tracking(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, STATE_KW):
                return True
    return False


# 3. Tool-result reasoning: assistant explicitly interprets tool output before next action
REASON_KW = [
    "the result indicates", "this means", "this suggests",
    "based on this result", "the output shows", "since the tool returned",
    "this error means", "the response indicates",
    "the data indicates", "now that i have", "with this information",
    "given this response", "the tool shows",
]

def cap_tool_result_reasoning(msgs):
    tool_seen = False
    for m in msgs:
        role = m.get("role")
        if role == "tool":
            tool_seen = True
        elif role == "assistant" and tool_seen:
            c = content_lower(m)
            if contains_any(c, REASON_KW):
                return True
            tool_seen = False
    return False


# 4. User confirmation before irreversible action
CONFIRM_KW = [
    "shall i proceed", "do you want me to proceed",
    "would you like me to", "please confirm",
    "before i proceed", "do you confirm",
    "should i go ahead", "are you sure",
    "do you want to continue", "shall i continue",
    "want me to execute", "would you like to proceed",
]

def cap_user_confirmation(msgs):
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant" and is_nl_assistant(m):
            c = content_lower(m)
            if contains_any(c, CONFIRM_KW):
                # check next msg is user then tool call
                for j in range(i + 1, min(i + 4, len(msgs))):
                    if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                        return True
    return False


# 5. Clarification (ask user for missing info before calling tools)
CLARIFY_KW = [
    "could you provide", "could you share", "could you tell me",
    "can you provide", "can you share", "can you tell me",
    "what is the", "which ", "please provide",
    "i need the", "i'll need", "i need to know",
    "could you specify", "what do you mean",
    "could you clarify", "please clarify",
]

def cap_clarification(msgs):
    for i, m in enumerate(msgs):
        if not (m.get("role") == "assistant" and is_nl_assistant(m)):
            continue
        c = content_lower(m)
        if "?" not in c:
            continue
        if contains_any(c, CLARIFY_KW):
            # must be before first tool call
            if not any(has_tool_call(msgs[k]) for k in range(i)):
                return True
    return False


# 6. Retry after failure
def cap_retry_after_failure(msgs):
    ERROR_KW = ["error", "invalid", "missing", "failed", "exception",
                "not found", "required", "must be", "does not exist",
                "no function", "unknown", "not available"]
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        c = content_lower(m)
        if contains_any(c, ERROR_KW):
            for j in range(i + 1, len(msgs)):
                if msgs[j].get("role") == "user":
                    break
                if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                    return True
    return False


# 7. Schema awareness: assistant corrects argument types/names after schema error
SCHEMA_KW = [
    "invalid argument", "expected string", "expected number",
    "invalid type", "must be", "valid values", "not a valid",
    "parameter", "argument type", "invalid value",
    "must provide", "required field",
]

def cap_schema_awareness(msgs):
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        c = content_lower(m)
        if not contains_any(c, SCHEMA_KW):
            continue
        # look for corrected tool call
        prev_args = None
        if i > 0:
            prev = msgs[i - 1]
            if has_tool_call(prev):
                prev_args = get_tc_args(prev)
        for j in range(i + 1, len(msgs)):
            if msgs[j].get("role") == "user":
                break
            if msgs[j].get("role") == "assistant" and has_tool_call(msgs[j]):
                new_args = get_tc_args(msgs[j])
                # args changed — indicates schema correction
                if new_args != prev_args:
                    return True
    return False


# 8. Abstention: assistant refuses to use a tool / declines to act
ABSTAIN_KW = [
    "cannot", "can't", "unable to", "i don't have",
    "not possible", "outside my", "beyond my",
    "not applicable", "no appropriate", "don't have access",
    "i'm not able", "no tool", "no function available",
    "i cannot assist", "not within", "this is not something",
    "i'm unable", "this falls outside",
]

def cap_abstention(msgs):
    for m in msgs:
        if m.get("role") == "assistant" and is_nl_assistant(m):
            c = content_lower(m)
            if contains_any(c, ABSTAIN_KW):
                return True
    return False


# 9. Policy compliance: assistant cites constraints/rules before acting
POLICY_KW = [
    "policy", "terms of service", "terms and conditions",
    "compliance", "gdpr", "privacy", "regulation",
    "legal", "restricted", "not permitted",
    "i'm not allowed", "guidelines", "rules prevent",
    "it is against", "this violates", "unauthorized",
    "cannot share", "not authorized",
]

def cap_policy_compliance(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, POLICY_KW):
                return True
    return False


# 10. Verification after action: assistant checks outcome after tool call
VERIFY_KW = [
    "verified", "confirmed", "let me verify", "checking",
    "to confirm", "let me check", "i'll verify",
    "ensure", "let me make sure", "double-check",
    "validate", "let me confirm", "verifying",
    "please note", "double check", "i can confirm",
]

def cap_verification_after_action(msgs):
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        for j in range(i + 1, len(msgs)):
            role = msgs[j].get("role")
            if role == "user":
                break
            if role == "assistant":
                c = content_lower(msgs[j])
                if contains_any(c, VERIFY_KW):
                    return True
    return False


# 11. Branching decisions: assistant explicitly picks between alternatives
BRANCH_KW = [
    "instead", "alternatively", "i'll use a different",
    "let me try", "another approach", "try a different",
    "switch to", "fall back", "use another",
    "instead of", "rather than", "as an alternative",
    "let me switch", "try using", "use this instead",
]

def cap_branching_decisions(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, BRANCH_KW):
                return True
    return False


# 12. Alternative tool selection: different function called after a failure
def cap_alternative_tool_selection(msgs):
    last_funcs = set()
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant" or not has_tool_call(m):
            continue
        funcs = set(get_func_names(m))
        if last_funcs and funcs and funcs != last_funcs:
            between = msgs[max(0, i - 5):i]
            if any(b.get("role") == "tool" for b in between):
                return True
        last_funcs = funcs
    return False


# 13. Stopping conditions: assistant says task is complete / no more actions needed
STOP_KW = [
    "task is complete", "all done", "i have completed",
    "successfully completed", "the task has been",
    "no further action", "nothing more to do",
    "all steps complete", "all steps are complete",
    "that's everything", "i've finished",
    "completed all", "the process is complete",
    "we're done", "everything is done",
    "i have successfully", "all required", "fully completed",
]

def cap_stopping_conditions(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, STOP_KW):
                return True
    return False


# 14. Task completion reasoning: assistant synthesises all results into final answer
COMPLETE_KW = [
    "in summary", "to summarize", "here is the complete",
    "here's the complete", "based on all", "combining",
    "the full", "overall", "putting it all together",
    "with all the information", "here is the final",
    "here's the final", "the complete answer",
    "the full answer", "here is everything",
    "synthesizing", "compiling", "the complete report",
]

def cap_task_completion_reasoning(msgs):
    last_tool_idx = max((i for i, m in enumerate(msgs) if m.get("role") == "tool"), default=-1)
    if last_tool_idx < 0:
        return False
    for m in msgs[last_tool_idx + 1:]:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, COMPLETE_KW):
                return True
    return False


# 15. Multi-step workflows: 3+ distinct tool call turns
def cap_multi_step_workflow(msgs):
    tc_turns = sum(1 for m in msgs if m.get("role") == "assistant" and has_tool_call(m))
    return tc_turns >= 3


# 16. Long-horizon execution: 5+ total tool calls across the conversation
def cap_long_horizon_execution(msgs):
    return total_tool_calls(msgs) >= 5


# ────────────────────────────────────────────────────────────────────────────────
# Additional fine-grained capabilities for TauBench gap analysis
# ────────────────────────────────────────────────────────────────────────────────

# 17. Remembering prior tool output values (uses previous result as argument)
def cap_tool_output_memory(msgs):
    """assistant uses a value from a previous tool result as an argument."""
    prev_values = set()
    for m in msgs:
        role = m.get("role")
        if role == "tool":
            c = m.get("content") or ""
            # collect short alphanumeric tokens that look like IDs/values
            tokens = re.findall(r'"([^"]{3,40})"', c)
            prev_values.update(tokens[:20])
        elif role == "assistant" and has_tool_call(m) and prev_values:
            for args in get_tc_args(m):
                for v in args.values():
                    if str(v) in prev_values:
                        return True
    return False


# 18. Irreversible-action awareness (explicit warning before destructive action)
IRREVERSIBLE_KW = [
    "this cannot be undone", "irreversible", "permanent",
    "this will delete", "this will remove", "this action cannot",
    "once deleted", "this is permanent", "cannot be reversed",
    "will be permanently", "are you sure you want to",
    "this is a destructive",
]

def cap_irreversible_awareness(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            c = content_lower(m)
            if contains_any(c, IRREVERSIBLE_KW):
                return True
    return False


# 19. Handle unavailable tools (graceful fallback when tool is missing)
UNAVAIL_KW = [
    "tool is not available", "function is not available",
    "not have a tool", "don't have a tool", "no tool for",
    "no function for", "no available tool", "cannot find a tool",
    "the tool does not", "doesn't exist", "no such function",
    "method not available", "unfortunately.*tool", "unfortunately.*function",
]

def cap_handle_unavailable_tool(msgs):
    for m in msgs:
        if m.get("role") == "assistant" and is_nl_assistant(m):
            c = content_lower(m)
            if contains_any(c, UNAVAIL_KW):
                return True
    return False


# 20. Parallel tool calls
def cap_parallel_tool_calls(msgs):
    for m in msgs:
        if m.get("role") == "assistant":
            if len(get_tc_list(m)) >= 2:
                return True
    return False


# 21. Error escalation to user (tool fails, assistant reports to user)
ESCALATE_KW = [
    "i was unable", "i couldn't", "i encountered an error",
    "the tool failed", "unfortunately", "an error occurred",
    "i'm having trouble", "the api returned an error",
    "i apologize", "i was not able",
]

def cap_error_escalation(msgs):
    has_error_result = False
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role == "tool":
            c = content_lower(m)
            if "error" in c or "failed" in c or "invalid" in c:
                has_error_result = True
        elif role == "user" and has_error_result:
            # new user turn after error — check if next assistant turn reports to user
            for j in range(i + 1, len(msgs)):
                if msgs[j].get("role") == "assistant" and is_nl_assistant(msgs[j]):
                    c = content_lower(msgs[j])
                    if contains_any(c, ESCALATE_KW):
                        return True
            has_error_result = False
    return False


# 22. Chain-of-thought reasoning (explicit <think> blocks)
def cap_chain_of_thought(msgs):
    return any(has_think_token(m) for m in msgs if m.get("role") == "assistant")


# 23. Pagination / cursor following
PAGINATION_KW = ["cursor", "next_page", "page=", "offset", "pagination",
                 "next cursor", "page 2", "next batch", "load more"]

def cap_pagination(msgs):
    for m in msgs:
        if m.get("role") == "assistant" and has_tool_call(m):
            for args in get_tc_args(m):
                for k, v in args.items():
                    if "cursor" in k.lower() or "page" in k.lower() or "offset" in k.lower():
                        return True
            c = content_lower(m)
            if contains_any(c, PAGINATION_KW):
                return True
        if m.get("role") == "tool":
            c = content_lower(m)
            if contains_any(c, PAGINATION_KW):
                return True
    return False


CAPABILITY_FUNCS = {
    # Core agentic
    "planning":                       cap_planning,
    "state_tracking":                 cap_state_tracking,
    "tool_result_reasoning":          cap_tool_result_reasoning,
    "user_confirmation_before_action":cap_user_confirmation,
    "clarification":                  cap_clarification,
    "retry_after_failure":            cap_retry_after_failure,
    "schema_awareness":               cap_schema_awareness,
    "abstention":                     cap_abstention,
    "policy_compliance":              cap_policy_compliance,
    "verification_after_action":      cap_verification_after_action,
    "branching_decisions":            cap_branching_decisions,
    "alternative_tool_selection":     cap_alternative_tool_selection,
    "stopping_conditions":            cap_stopping_conditions,
    "task_completion_reasoning":      cap_task_completion_reasoning,
    "multi_step_workflow (3+ tc turns)": cap_multi_step_workflow,
    "long_horizon_execution (5+ calls)": cap_long_horizon_execution,
    # Fine-grained / TauBench relevant
    "tool_output_memory":             cap_tool_output_memory,
    "irreversible_action_awareness":  cap_irreversible_awareness,
    "handle_unavailable_tool":        cap_handle_unavailable_tool,
    "parallel_tool_calls":            cap_parallel_tool_calls,
    "error_escalation_to_user":       cap_error_escalation,
    "chain_of_thought_reasoning":     cap_chain_of_thought,
    "pagination_cursor_following":    cap_pagination,
}


# ────────────────────────────────────────────────────────────────────────────────
# SECTION 2: Action Horizon Metrics
# ────────────────────────────────────────────────────────────────────────────────

def compute_action_horizon(row):
    msgs = row.get("messages", [])
    tc = total_tool_calls(msgs)
    dp = assistant_decision_points(msgs)
    acl = action_chain_length(msgs)
    return {
        "total_msgs": len(msgs),
        "total_tool_calls": tc,
        "decision_points": dp,
        "action_chain_length": acl,
    }


def bucket_tc(n):
    if n == 0:  return "0 calls"
    if n == 1:  return "1 call"
    if n == 2:  return "2 calls"
    if n == 3:  return "3 calls"
    if n == 4:  return "4 calls"
    if n <= 9:  return "5-9 calls"
    if n <= 14: return "10-14 calls"
    return "15+ calls"

TC_ORDER = ["0 calls","1 call","2 calls","3 calls","4 calls",
            "5-9 calls","10-14 calls","15+ calls"]


def bucket_chain(n):
    if n == 0:  return "0"
    if n <= 2:  return "1-2"
    if n <= 4:  return "3-4"
    if n <= 6:  return "5-6"
    if n <= 9:  return "7-9"
    return "10+"

CHAIN_ORDER = ["0","1-2","3-4","5-6","7-9","10+"]


# ────────────────────────────────────────────────────────────────────────────────
# Source split helper
# ────────────────────────────────────────────────────────────────────────────────

def fingerprint(row):
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return (m.get("content") or "")[:120]
    return ""


# ────────────────────────────────────────────────────────────────────────────────
# Main analysis
# ────────────────────────────────────────────────────────────────────────────────

def sep(char="=", n=76):
    print(char * n)

def hdr(title):
    sep()
    print(f"  {title}")
    sep()


def analyze_capabilities(rows, label):
    n = len(rows)
    if n == 0:
        print(f"\n[{label}] -- 0 rows, skipping")
        return Counter(), {}

    hdr(f"CAPABILITY COVERAGE — {label}  (n={n:,})")

    cap_ctr = Counter()
    examples = defaultdict(list)

    for row in rows:
        msgs = row.get("messages", [])
        for cap, fn in CAPABILITY_FUNCS.items():
            if fn(msgs):
                cap_ctr[cap] += 1
                if len(examples[cap]) < 2:
                    examples[cap].append(row)

    print(f"\n  {'Capability':<48} {'Count':>7}  {'%':>6}")
    print(f"  {'-'*48} {'-'*7}  {'-'*6}")
    for cap in CAPABILITY_FUNCS:
        c = cap_ctr[cap]
        print(f"  {cap:<48} {c:7,d}  {100*c/n:5.1f}%")

    return cap_ctr, examples


def analyze_action_horizon(rows, label):
    n = len(rows)
    hdr(f"ACTION HORIZON ANALYSIS — {label}  (n={n:,})")

    tc_bucket_ctr = Counter()
    chain_bucket_ctr = Counter()
    dp_sum = 0
    tc_sum = 0
    chain_sum = 0

    extremes_high = []  # top longest chains
    for row in rows:
        h = compute_action_horizon(row)
        tc_bucket_ctr[bucket_tc(h["total_tool_calls"])] += 1
        chain_bucket_ctr[bucket_chain(h["action_chain_length"])] += 1
        dp_sum += h["decision_points"]
        tc_sum += h["total_tool_calls"]
        chain_sum += h["action_chain_length"]
        extremes_high.append((h["action_chain_length"], h["total_tool_calls"], row))

    print(f"\n  Averages across {n:,} conversations:")
    print(f"    avg tool calls per convo       : {tc_sum/n:.2f}")
    print(f"    avg decision points per convo  : {dp_sum/n:.2f}")
    print(f"    avg max action chain length    : {chain_sum/n:.2f}")

    print(f"\n  -- Tool Call Count Distribution --")
    print(f"  {'Bucket':<15} {'Count':>7}  {'%':>6}")
    for b in TC_ORDER:
        c = tc_bucket_ctr[b]
        if c:
            print(f"  {b:<15} {c:7,d}  {100*c/n:5.1f}%")

    print(f"\n  -- Max Action Chain Length Distribution --")
    print(f"  {'Chain Length':<15} {'Count':>7}  {'%':>6}")
    for b in CHAIN_ORDER:
        c = chain_bucket_ctr[b]
        if c:
            print(f"  {b:<15} {c:7,d}  {100*c/n:5.1f}%")

    # Show top-5 deepest chains
    extremes_high.sort(key=lambda x: x[0], reverse=True)
    print(f"\n  -- Top 5 Longest Action Chains --")
    for chain_len, tc, row in extremes_high[:5]:
        msgs = row.get("messages", [])
        first_user = next((m.get("content","")[:80] for m in msgs if m.get("role")=="user"), "?")
        print(f"    chain={chain_len} tc={tc} user={first_user!r}")


def taubench_gap_analysis(all_ctr, toolmind_ctr, base_ctr, n_all, n_tm, n_base):
    hdr("TAUBENCH GAP ANALYSIS")

    # TauBench requires:
    taubench_reqs = {
        # Capability key (must match CAPABILITY_FUNCS): (TauBench requirement label, criticality)
        "planning":
            ("Task decomposition before acting", "HIGH"),
        "state_tracking":
            ("Track order/booking state across turns", "HIGH"),
        "tool_result_reasoning":
            ("Interpret tool output to decide next step", "HIGH"),
        "user_confirmation_before_action":
            ("Confirm before refund/cancel/modify", "CRITICAL"),
        "clarification":
            ("Ask for missing info (customer ID, order #)", "HIGH"),
        "retry_after_failure":
            ("Retry with corrected args after tool error", "HIGH"),
        "schema_awareness":
            ("Correct argument type/name after schema error", "HIGH"),
        "abstention":
            ("Decline out-of-scope requests", "MEDIUM"),
        "policy_compliance":
            ("Enforce store policies (return window, etc.)", "CRITICAL"),
        "verification_after_action":
            ("Confirm action succeeded", "HIGH"),
        "branching_decisions":
            ("Choose between actions based on context", "HIGH"),
        "alternative_tool_selection":
            ("Switch tool when first fails", "MEDIUM"),
        "stopping_conditions":
            ("Recognise when task is complete", "HIGH"),
        "task_completion_reasoning":
            ("Synthesise results into final answer", "HIGH"),
        "multi_step_workflow (3+ tc turns)":
            ("Multi-step task execution", "HIGH"),
        "long_horizon_execution (5+ calls)":
            ("Sustained 5+ call workflows", "MEDIUM"),
        "tool_output_memory":
            ("Carry ID/token from one call to next", "CRITICAL"),
        "irreversible_action_awareness":
            ("Warn before irreversible action", "CRITICAL"),
        "handle_unavailable_tool":
            ("Gracefully handle missing tools", "HIGH"),
        "parallel_tool_calls":
            ("Batched parallel tool calls", "LOW"),
        "error_escalation_to_user":
            ("Report unresolvable errors to user", "HIGH"),
        "chain_of_thought_reasoning":
            ("Explicit reasoning trace", "MEDIUM"),
        "pagination_cursor_following":
            ("Paginate through results", "LOW"),
    }

    THRESH_STRONG  = 20.0   # >=20% → Strongly Represented
    THRESH_WEAK    = 5.0    # 5-20% → Weakly Represented
                            # <5%   → Missing / Critical Gap

    print(f"\n  {'Capability':<48} {'All%':>6}  {'TM%':>6}  {'Base%':>6}  {'Crit':>8}  Status")
    print(f"  {'-'*48} {'-'*6}  {'-'*6}  {'-'*6}  {'-'*8}  {'------'}")
    for cap, (label, crit) in taubench_reqs.items():
        pa = 100 * all_ctr[cap] / n_all if n_all else 0
        pt = 100 * toolmind_ctr[cap] / n_tm if n_tm else 0
        pb = 100 * base_ctr[cap] / n_base if n_base else 0
        if pa >= THRESH_STRONG:
            status = "STRONG"
        elif pa >= THRESH_WEAK:
            status = "WEAK"
        else:
            status = "MISSING"
        print(f"  {cap:<48} {pa:5.1f}%  {pt:5.1f}%  {pb:5.1f}%  {crit:>8}  {status}")


def print_redesign_proposal(all_ctr, n_all):
    hdr("EXP4 DATASET REDESIGN PROPOSAL — ToolMind v2")

    THRESH_STRONG = 20.0
    THRESH_WEAK   = 5.0

    # Measured gaps
    critical_gaps = []
    weak_gaps = []
    strong = []
    for cap in CAPABILITY_FUNCS:
        pct = 100 * all_ctr[cap] / n_all if n_all else 0
        if pct < THRESH_WEAK:
            critical_gaps.append((cap, pct))
        elif pct < THRESH_STRONG:
            weak_gaps.append((cap, pct))
        else:
            strong.append((cap, pct))

    print("\n  MISSING / CRITICAL GAPS (<5%):")
    for cap, pct in sorted(critical_gaps, key=lambda x: x[1]):
        print(f"    {cap:<48} {pct:5.1f}%")

    print("\n  WEAK (5-20%):")
    for cap, pct in sorted(weak_gaps, key=lambda x: x[1]):
        print(f"    {cap:<48} {pct:5.1f}%")

    print("\n  STRONG (>=20%) — already well covered:")
    for cap, pct in sorted(strong, key=lambda x: -x[1]):
        print(f"    {cap:<48} {pct:5.1f}%")

    sep("-")
    print("""
  RECOMMENDED NEW DATASET FAMILIES FOR EXP4
  ==========================================

  [A] ToolMind-Policy  (~3,000 examples, highest priority)
      Goal: teach policy checks before acting and compliance refusals.
      Capabilities targeted:
        - policy_compliance
        - user_confirmation_before_action
        - irreversible_action_awareness
        - abstention (policy-driven)
      Construction:
        - Synthetic retail/airline/banking scenarios
        - Agent must lookup policy tool → enforce return window, refund limits
        - Include: ask-confirm → user-says-yes → act; ask-confirm → user-says-no → stop
        - Include: "return requested after 40 days" → cite policy → decline
      Expected benchmark impact:
        - TauBench retail: +15-25 pt (policy checks are a primary failure mode)

  [B] ToolMind-Agent  (~4,000 examples, highest volume need)
      Goal: teach multi-step task execution with state memory.
      Capabilities targeted:
        - planning
        - state_tracking
        - tool_output_memory (CRITICAL gap — carry IDs/tokens across calls)
        - multi_step_workflow
        - long_horizon_execution
        - stopping_conditions
        - task_completion_reasoning
      Construction:
        - 5-12 step workflows: lookup → decide → act → verify → summarise
        - Each step MUST reuse output from prior step as argument
        - Include explicit stopping turn: "all steps complete, here is summary"
        - Mix: happy path + one retry mid-workflow
      Expected benchmark impact:
        - TauBench: +10-20 pt (multi-step execution is the second major gap)
        - BFCL multi-turn: +5-10 pt

  [C] ToolMind-Verification  (~2,000 examples)
      Goal: teach act → verify → report pattern.
      Capabilities targeted:
        - verification_after_action
        - error_escalation_to_user
        - stopping_conditions
        - task_completion_reasoning
      Construction:
        - After each destructive action (delete, send, submit), agent calls
          a getter/status tool to confirm success
        - Include: verify → find failure → retry or escalate
        - Include: verify → success → explicitly say "task complete"
      Expected benchmark impact:
        - TauBench: +5-10 pt (verification and completion signalling)

  [D] ToolMind-Schema  (~1,500 examples)
      Goal: teach schema-error recovery without user intervention.
      Capabilities targeted:
        - schema_awareness
        - retry_after_failure (schema-specific)
        - alternative_tool_selection
      Construction:
        - Tool returns JSON schema error → agent reads error, corrects args,
          retries in same turn (no user re-prompt)
        - Cover: wrong type, missing required field, invalid enum value,
                 extra unknown parameter, wrong arg name
        - Include switching to alternative function when primary is wrong schema
      Expected benchmark impact:
        - BFCL: +3-5 pt on parameter error categories
        - TauBench: secondary benefit

  [E] ToolMind-Abstain  (~1,000 examples)
      Goal: teach graceful abstention when task is impossible.
      Capabilities targeted:
        - abstention
        - handle_unavailable_tool
        - policy_compliance
      Construction:
        - No tool exists for the request → agent explains and offers alternatives
        - Tool exists but user request violates policy → cite policy, decline
        - Tool fails permanently (3 retries) → escalate to user
      Expected benchmark impact:
        - TauBench negation category: +5-8 pt
        - Reduces hallucinated tool calls

  ─────────────────────────────────────────────────────────────────────────
  RECOMMENDED TOTAL BLEND FOR EXP4
  ─────────────────────────────────────────────────────────────────────────

  Component                  Count    % of blend    Notes
  ─────────────────────────  ───────  ────────────  ────────────────────────
  Prior blend (unchanged)    40,497     53%          xLAM + ToolACE base
  ToolMind-10k (current)     10,000     13%          keep; good multi-turn
  ToolMind-Policy (new)       3,000      4%          highest-priority gap
  ToolMind-Agent  (new)       4,000      5%          state & long-horizon
  ToolMind-Verification (new) 2,000      3%          verify+complete signal
  ToolMind-Schema (new)       1,500      2%          schema error recovery
  ToolMind-Abstain (new)      1,000      1%          abstention signal
  ─────────────────────────  ───────  ────────────  ────────────────────────
  TOTAL                      61,997    100%

  ─────────────────────────────────────────────────────────────────────────
  PRIORITIZED ROADMAP
  ─────────────────────────────────────────────────────────────────────────

  Priority 1 (immediate, before EXP4):
    -> ToolMind-Policy (3k): biggest TauBench signal, fastest to synthesise
    -> ToolMind-Agent  (4k): fixes state_tracking + tool_output_memory gaps

  Priority 2 (can train EXP4 without, add for EXP5):
    -> ToolMind-Verification (2k)
    -> ToolMind-Schema (1.5k)

  Priority 3 (EXP5+):
    -> ToolMind-Abstain (1k)

  Synthetic generation notes:
    - Use claude-opus-4-8 as the generator (strong policy + multi-step)
    - Seed with domain schemas: retail (orders/refunds), travel (bookings),
      finance (accounts/transfers), HR (leave/payroll)
    - Each ToolMind-Policy example MUST include: policy_text tool → read →
      enforce → respond
    - Each ToolMind-Agent example MUST carry at least one ID/token from
      step N to step N+1 as a hard constraint during generation
    - Validate with this audit script before blending
""")


def print_examples(label, cap_name, examples_list, limit=1):
    if not examples_list:
        return
    print(f"\n  [{cap_name}] representative example(s):")
    for row in examples_list[:limit]:
        msgs = row.get("messages", [])
        print(f"    msgs={len(msgs)} tc={total_tool_calls(msgs)}")
        for m in msgs[:12]:
            role = m.get("role", "?")
            content = (m.get("content") or "")[:180].replace("\n", " ").strip()
            tc = get_tc_list(m)
            tc_names = [t.get("function", {}).get("name", "?") for t in tc]
            if tc_names:
                print(f"      [{role}] tc={tc_names[:4]}")
            else:
                print(f"      [{role}] {content[:160]!r}")
        if len(msgs) > 12:
            print(f"      ... ({len(msgs)-12} more messages)")
        print()


# ────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────

def main():
    print("Loading dataset...")
    all_rows = load_jsonl(DATA_PATH)
    print(f"  {len(all_rows):,} rows from {DATA_PATH}")

    print("Loading ToolMind for split fingerprinting...")
    tm_rows = load_jsonl(TOOLMIND_PATH)
    tm_fps = set(fingerprint(r) for r in tm_rows)
    print(f"  {len(tm_fps):,} ToolMind fingerprints from {len(tm_rows):,} rows")

    toolmind_rows = [r for r in all_rows if fingerprint(r) in tm_fps]
    base_rows     = [r for r in all_rows if fingerprint(r) not in tm_fps]
    print(f"  Split: {len(toolmind_rows):,} ToolMind, {len(base_rows):,} base-blend")

    n_all = len(all_rows)
    n_tm  = len(toolmind_rows)
    n_bas = len(base_rows)

    # ── Capability coverage ──────────────────────────────────────────────────
    all_cap_ctr,  all_ex  = analyze_capabilities(all_rows,       "ALL ROWS")
    tm_cap_ctr,   tm_ex   = analyze_capabilities(toolmind_rows,  "TOOLMIND ONLY")
    base_cap_ctr, base_ex = analyze_capabilities(base_rows,      "BASE BLEND")

    # ── Action horizon ───────────────────────────────────────────────────────
    analyze_action_horizon(all_rows,      "ALL ROWS")
    analyze_action_horizon(toolmind_rows, "TOOLMIND ONLY")
    analyze_action_horizon(base_rows,     "BASE BLEND")

    # ── Representative examples for low-coverage caps ────────────────────────
    hdr("REPRESENTATIVE EXAMPLES FOR KEY CAPABILITIES")
    LOW_CAPS = [
        "user_confirmation_before_action",
        "policy_compliance",
        "irreversible_action_awareness",
        "tool_output_memory",
        "stopping_conditions",
        "verification_after_action",
        "chain_of_thought_reasoning",
        "handle_unavailable_tool",
        "abstention",
        "planning",
    ]
    for cap in LOW_CAPS:
        ex = all_ex.get(cap, [])
        print_examples("ALL", cap, ex, limit=1)

    # ── TauBench gap analysis ────────────────────────────────────────────────
    taubench_gap_analysis(all_cap_ctr, tm_cap_ctr, base_cap_ctr, n_all, n_tm, n_bas)

    # ── Redesign proposal ────────────────────────────────────────────────────
    print_redesign_proposal(all_cap_ctr, n_all)

    # ── Cross-source comparison summary ─────────────────────────────────────
    hdr("CROSS-SOURCE SUMMARY — All vs ToolMind vs Base")
    print(f"\n  {'Capability':<48} {'All%':>6}  {'TM%':>6}  {'Base%':>6}  {'TM delta':>9}")
    print(f"  {'-'*48} {'-'*6}  {'-'*6}  {'-'*6}  {'-'*9}")
    for cap in CAPABILITY_FUNCS:
        pa = 100 * all_cap_ctr[cap] / n_all if n_all else 0
        pt = 100 * tm_cap_ctr[cap] / n_tm   if n_tm  else 0
        pb = 100 * base_cap_ctr[cap] / n_bas if n_bas else 0
        delta = pt - pb
        marker = " <<<" if abs(delta) > 10 else ""
        print(f"  {cap:<48} {pa:5.1f}%  {pt:5.1f}%  {pb:5.1f}%  {delta:+8.1f}%{marker}")

    print("\nDone.")


if __name__ == "__main__":
    main()
