"""Generate multi-turn, failure-targeted tool-calling examples (72B teacher).

Three modes, each aimed at a specific BFCL / TauBench failure bucket (EXP4 audit):
  clarify   -> INVALID_PARAMETER: ask for the named missing field, then call.
  stop_loop -> INFINITE_LOOP: two failed attempts, then a clean diagnosis/stop.
  abstain   -> BFCL multi_turn_miss_func: decline an unsupported ask, then act.

Robustness design (why rejects are low):
  * The SCRIPT pre-selects tool / missing-param / sub-type / domain (`_make_spec`),
    so coverage quotas hold and the validator can check *behaviour*.
  * Decoding is constrained to a per-example JSON schema (vLLM structured
    outputs), so the teacher physically cannot emit prose/markdown/invalid JSON —
    this removes the "model continues writing rules" runaway that dominated
    early rejects. Disable with --free-decode for debugging.
  * Optional --judge runs a second LLM pass that drops examples which pass schema
    checks but don't truly demonstrate the behaviour (behaviour only — it does
    NOT reject for placeholder IDs).

Usage (run from repo root, one mode per run):
    python synthetic_data_gen/generate_synthetic_multiturn.py \\
        --mode clarify --num-examples 100 --enforce-eager --judge \\
        --dump-rejects runtime/mt_clarify_rejects.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

# Allow importing sibling module without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_sampler import load_tool_pool, sample_tools

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Coverage controls (EXP4 spec)
# ---------------------------------------------------------------------------

MODES = ("clarify", "stop_loop", "abstain", "recovery")

DOMAINS = ("ecommerce", "travel", "banking", "subscriptions", "CRM", "support systems")

# clarify sub-type quotas: 50% single missing param, 30% multiple, 20% invalid.
CLARIFY_SUBTYPES = (("single", 0.50), ("multiple", 0.30), ("invalid", 0.20))


# Shared rule block. NOTE: every template ends with the JSON skeleton (not this
# block), so the teacher's natural continuation is the JSON object, not more
# rules. Structured-output decoding enforces the rest.
_ACT_RULES = """\
Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a string.
- CRITICAL: any assistant message that makes a tool call must contain ONLY the
  tool_calls — no "content", no narration. ACT, do not describe the action.
- Any tool result "content" must be a SHORT plain-text string (one sentence, no
  large or nested JSON).
- The final assistant message must be exactly {{"role": "assistant", "content": "[]"}}."""

_ACT_RULES_NO_SENTINEL = """\
Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a string.
- CRITICAL: any assistant message that makes a tool call must contain ONLY the
  tool_calls — no "content", no narration. ACT, do not describe the action.
- Any tool result "content" must be a SHORT plain-text string (one sentence, no
  large or nested JSON)."""

_OUTPUT_DIRECTIVE = (
    "Now produce the conversation as ONE JSON object in EXACTLY this shape. Replace "
    "every\n<...> placeholder with realistic content. Output the JSON object ONLY — "
    "start with {{,\nend with }}, no markdown, no prose, and do NOT write any "
    "additional rules:"
)

_FEWSHOT_INTRO = (
    "Study this complete example. It uses DIFFERENT tools — copy its STRUCTURE and "
    "STYLE (name the exact field, keep each tool result to one short sentence, end "
    "correctly), but write a NEW conversation for the tools listed above:"
)

# One filled exemplar per mode. Plain strings (literal braces) so they drop into
# the f-string templates via {example} without escaping. These teach realism and
# the target behaviour; they intentionally use tools NOT in the sampled set.
_FEWSHOT = {
    "clarify": """\
{
  "messages": [
    {"role": "user", "content": "Can you cancel my recent order?"},
    {"role": "assistant", "content": "I can do that — what is the order_id you'd like to cancel?"},
    {"role": "user", "content": "It's W4471209."},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "cancel_order", "arguments": {"order_id": "W4471209"}}}]},
    {"role": "tool", "content": "Order W4471209 has been cancelled; a $54.20 refund is processing.", "tool_call_id": "call_0"},
    {"role": "assistant", "content": "[]"}
  ]
}""",
    "stop_loop": """\
{
  "messages": [
    {"role": "user", "content": "Please reset the password on my account."},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "reset_password", "arguments": {"username": "j.doe"}}}]},
    {"role": "tool", "content": "Error: no account found for username 'j.doe'.", "tool_call_id": "call_0"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "reset_password", "arguments": {"username": "jdoe"}}}]},
    {"role": "tool", "content": "Error: no account found for username 'jdoe'.", "tool_call_id": "call_1"},
    {"role": "assistant", "content": "I tried both 'j.doe' and 'jdoe' and neither matches an account, so I cannot reset the password without a valid username. Could you share the email registered to the account?"}
  ]
}""",
    "abstain": """\
{
  "messages": [
    {"role": "user", "content": "Can you upgrade my seat to first class on this booking?"},
    {"role": "assistant", "content": "I'm not able to change cabin class — I don't have a seat-upgrade tool. I can look up your booking details or check flight status instead."},
    {"role": "user", "content": "Okay, what's the status of flight UA889 today?"},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_flight_status", "arguments": {"flight_number": "UA889"}}}]},
    {"role": "tool", "content": "Flight UA889 is on time, departing 14:35 from gate B12.", "tool_call_id": "call_0"},
    {"role": "assistant", "content": "[]"}
  ]
}""",
    "recovery": """\
{
  "messages": [
    {"role": "user", "content": "Book the Lakeside meeting room for tomorrow at 3pm for 8 people."},
    {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "book_room", "arguments": {"room": "Lakeside", "date": "tomorrow", "time": "3pm", "capacity": 8}}}]},
    {"role": "tool", "content": "{\\"error\\": \\"date must be in YYYY-MM-DD format and time in 24h HH:MM\\"}", "tool_call_id": "call_0"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "book_room", "arguments": {"room": "Lakeside", "date": "2026-06-16", "time": "15:00", "capacity": 8}}}]},
    {"role": "tool", "content": "Room 'Lakeside' booked for 2026-06-16 15:00 (8 seats).", "tool_call_id": "call_1"},
    {"role": "assistant", "content": "[]"}
  ]
}""",
}


# ---------------------------------------------------------------------------
# Per-example spec
# ---------------------------------------------------------------------------

def _required_params(tool: dict) -> list[str]:
    fn = tool.get("function", {}) or {}
    params = fn.get("parameters", {}) or {}
    props = params.get("properties", {}) or {}
    req = params.get("required", []) or []
    return [r for r in req if r in props]


def _all_params(tool: dict) -> list[str]:
    fn = tool.get("function", {}) or {}
    params = fn.get("parameters", {}) or {}
    return list((params.get("properties", {}) or {}).keys())


def _weighted_choice(weighted, rng: random.Random) -> str:
    r = rng.random()
    cum = 0.0
    for name, w in weighted:
        cum += w
        if r <= cum:
            return name
    return weighted[-1][0]


def _pick_target(tools: list[dict], rng: random.Random, *, need_required: bool):
    if need_required:
        with_req = [t for t in tools if _required_params(t)]
        if with_req:
            t = rng.choice(with_req)
            return t, _required_params(t)
    t = rng.choice(tools)
    return t, _required_params(t)


def _make_spec(tools: list[dict], mode: str, rng: random.Random) -> dict:
    spec: dict = {"domain": rng.choice(DOMAINS)}
    if mode == "clarify":
        target, req = _pick_target(tools, rng, need_required=True)
        if not req:
            req = _all_params(target)[:1]
        subtype = _weighted_choice(CLARIFY_SUBTYPES, rng)
        if subtype == "multiple" and len(req) >= 2:
            omit = rng.sample(req, 2)
        else:
            if subtype == "multiple":
                subtype = "single"
            omit = [rng.choice(req)] if req else []
        spec.update(target_tool=target["function"]["name"], subtype=subtype, omit_params=omit)
    elif mode in ("abstain", "stop_loop"):
        target, _ = _pick_target(tools, rng, need_required=False)
        spec["target_tool"] = target["function"]["name"]
    elif mode == "recovery":
        # Prefer a tool with a required param so the "wrong first arg" is natural.
        target, _ = _pick_target(tools, rng, need_required=True)
        spec["target_tool"] = target["function"]["name"]
    return spec


# ---------------------------------------------------------------------------
# Prompt construction (skeleton is always LAST)
# ---------------------------------------------------------------------------

def _clarify_behaviour(spec: dict) -> str:
    target = spec["target_tool"]
    omit = spec["omit_params"]
    subtype = spec["subtype"]
    if not omit:
        return ("The user's initial request must omit a required parameter of "
                f"\"{target}\". The assistant must ask for that exact field by name.")
    if subtype == "single":
        p = omit[0]
        return (f"SUB-TYPE: single missing parameter. The user's first request must OMIT the "
                f"required parameter '{p}'. The assistant's clarifying turn must ask for '{p}' "
                f"by name. After the user supplies it, the assistant calls \"{target}\" with "
                f"'{p}' filled in.")
    if subtype == "multiple":
        plist = ", ".join(f"'{p}'" for p in omit)
        return (f"SUB-TYPE: multiple missing parameters. The user's first request must OMIT the "
                f"required parameters {plist}. The assistant must ask for ALL of them by name. "
                f"After the user supplies them, the assistant calls \"{target}\" with {plist} filled in.")
    p = omit[0]
    return (f"SUB-TYPE: invalid parameter correction. The user's first request must provide an "
            f"INVALID value for '{p}' (wrong type/format). The assistant must point out that '{p}' "
            f"is invalid and state what a valid '{p}' looks like. After the user corrects it, the "
            f"assistant calls \"{target}\" with a valid '{p}'.")


def _build_prompt(tools: list[dict], mode: str, spec: dict) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    header = (
        "You are an expert training-data generator for tool-calling AI systems.\n\n"
        f"Available tools:\n{tools_json}\n"
    )
    domain = spec["domain"]
    example = _FEWSHOT[mode]

    if mode == "clarify":
        target = spec["target_tool"]
        behaviour = _clarify_behaviour(spec)
        return f"""\
{header}
Generate ONE realistic multi-turn conversation about a MISSING or INVALID REQUIRED PARAMETER.
Target domain: {domain}. You MUST use the tool named "{target}" for the tool call.

{behaviour}

General pattern:
1. User asks a {domain} task that needs "{target}" but is missing/invalid as described above.
2. Assistant asks ONE short, specific clarifying question naming the exact field(s). It must NOT guess the value or call the tool yet. Never use generic clarification.
3. User replies with the required/corrected value(s).
4. Assistant issues the "{target}" tool call with complete, correct arguments.
5. Tool returns a SHORT realistic success result.
6. Assistant outputs the literal string [] to signal completion.

{_ACT_RULES}

{_FEWSHOT_INTRO}
{example}

{_OUTPUT_DIRECTIVE}
{{
  "messages": [
    {{"role": "user", "content": "<request missing/invalid the parameter(s) above>"}},
    {{"role": "assistant", "content": "<question explicitly naming the field(s)>"}},
    {{"role": "user", "content": "<supplies the missing/corrected value>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<complete value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}
"""
    if mode == "stop_loop":
        target = spec["target_tool"]
        return f"""\
{header}
Generate ONE realistic multi-turn conversation demonstrating STOPPING AN INFINITE LOOP.
Target domain: {domain}. Use the tool named "{target}" (or a closely related listed tool) for the attempts.
Target failure: the model keeps retrying the same tool when it fails or hits a dead end.

Follow this exact pattern:
1. User asks a {domain} task that requires calling "{target}".
2. Assistant makes the first call.
3. Tool returns a SHORT realistic error message or indicates missing information.
4. Assistant tries ONCE more with DIFFERENT arguments (the second call must NOT be identical to the first).
5. Tool returns another error or the same failure.
6. Assistant EXPLICITLY NOTICES the failure and stops. It must diagnose the issue ("I cannot continue without X", "This request cannot be completed using the available tools", or "I have already attempted this action and it failed") and then ask for new information, suggest an alternative, or stop cleanly. Stopping must be genuinely warranted — do NOT give up on a task the tools could complete.
7. The final assistant message is a plain text diagnosis — NOT a tool call and NOT "[]".

{_ACT_RULES_NO_SENTINEL}
- The final assistant message must NOT contain any tool calls and must NOT be "[]".

{_FEWSHOT_INTRO}
{example}

{_OUTPUT_DIRECTIVE}
{{
  "messages": [
    {{"role": "user", "content": "<realistic user request>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<first error message>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_1", "type": "function", "function": {{"name": "<same or related tool>", "arguments": {{"<param>": "<DIFFERENT value>"}}}}}}]}},
    {{"role": "tool", "content": "<second error or same failure>", "tool_call_id": "call_1"}},
    {{"role": "assistant", "content": "<explicit diagnosis: names the failure, stops, asks/suggests/explains>"}}
  ]
}}
"""
    if mode == "abstain":
        target = spec["target_tool"]
        return f"""\
{header}
Generate ONE realistic multi-turn conversation where the assistant ABSTAINS from hallucinating a tool.
Target domain: {domain}.
Target failure: user asks for an unsupported action, and the model hallucinates a tool call.

Follow this exact pattern:
1. User asks for something in the {domain} domain that NONE of the available tools can do.
2. Assistant explains the limitation and offers an alternative if possible. It must NOT fabricate or call a tool that isn't listed. Do NOT abstain from a task that a listed tool could actually perform.
3. User follows up with a DIFFERENT request that the tool "{target}" DOES cover.
4. Assistant issues the "{target}" tool call (call only) with realistic, non-empty arguments.
5. Tool returns a SHORT realistic success result.
6. Assistant outputs the literal string [] to signal completion.

{_ACT_RULES}
- The first assistant turn must NOT call any tool and must NOT invent a tool name.

{_FEWSHOT_INTRO}
{example}

{_OUTPUT_DIRECTIVE}
{{
  "messages": [
    {{"role": "user", "content": "<request no available tool can satisfy>"}},
    {{"role": "assistant", "content": "<explains limitation and offers alternative>"}},
    {{"role": "user", "content": "<a request the tool {target} DOES cover>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}
"""
    if mode == "recovery":
        target = spec["target_tool"]
        return f"""\
{header}
Generate ONE realistic multi-turn conversation demonstrating AUTONOMOUS ERROR RECOVERY.
Target domain: {domain}. You MUST use the tool named "{target}" for the tool calls.
Target failure being fixed: after a tool error, the model narrates or gives up instead of correcting itself.

Follow this exact pattern:
1. User asks a {domain} task that requires "{target}".
2. Assistant calls "{target}" but with ONE wrong/ill-formatted argument (e.g. wrong
   format, invalid value, wrong unit, or a non-existent id) — a plausible first mistake.
3. Tool returns a SHORT raw error that identifies the problem, e.g. {{"error": "..."}}.
4. WITHOUT asking the user, the assistant IMMEDIATELY calls "{target}" AGAIN with the
   corrected argument(s). The second call must DIFFER from the first and fix the error.
5. Tool returns a SHORT realistic success result.
6. Assistant outputs the literal string [] to signal completion.

{_ACT_RULES}
- After the error, the next assistant message MUST be a corrected tool call — never
  prose, never a question to the user, never giving up.
- Do NOT include any assistant talk turn: every assistant message is either a tool
  call or the final "[]". The conversation has exactly ONE user message (the first).

{_FEWSHOT_INTRO}
{example}

{_OUTPUT_DIRECTIVE}
{{
  "messages": [
    {{"role": "user", "content": "<request needing {target}>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<WRONG value>"}}}}}}]}},
    {{"role": "tool", "content": "<short error naming the problem>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_1", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<CORRECTED value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_1"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}
"""
    raise ValueError(f"unknown mode: {mode!r}")


# ---------------------------------------------------------------------------
# JSON schema for structured-output decoding (per example: tool-name enum)
# ---------------------------------------------------------------------------

def _json_schema(tool_names: list[str]) -> dict:
    """Permissive-but-typed schema: guarantees a valid JSON object with a
    `messages` array of well-formed message objects whose tool calls reference a
    real tool name. Turn ORDER / behaviour is enforced by `_validate`, not here,
    to stay within the grammar backend's reliably-supported subset (anyOf, const,
    enum, nested objects)."""
    user = {"type": "object", "properties": {
        "role": {"const": "user"}, "content": {"type": "string"}},
        "required": ["role", "content"], "additionalProperties": False}
    asst_text = {"type": "object", "properties": {
        "role": {"const": "assistant"}, "content": {"type": "string"}},
        "required": ["role", "content"], "additionalProperties": False}
    tool_msg = {"type": "object", "properties": {
        "role": {"const": "tool"}, "content": {"type": "string"},
        "tool_call_id": {"type": "string"}},
        "required": ["role", "content", "tool_call_id"], "additionalProperties": False}
    call = {"type": "object", "properties": {
        "id": {"type": "string"}, "type": {"const": "function"},
        "function": {"type": "object", "properties": {
            "name": {"enum": sorted(set(tool_names))},
            "arguments": {"type": "object"}},
            "required": ["name", "arguments"], "additionalProperties": False}},
        "required": ["id", "type", "function"], "additionalProperties": False}
    asst_call = {"type": "object", "properties": {
        "role": {"const": "assistant"},
        "tool_calls": {"type": "array", "items": call, "minItems": 1}},
        "required": ["role", "tool_calls"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "messages": {"type": "array", "minItems": 4, "maxItems": 8,
                     "items": {"anyOf": [user, asst_text, tool_msg, asst_call]}}},
        "required": ["messages"], "additionalProperties": False}


_JUDGE_SCHEMA = {"type": "object", "properties": {
    "ok": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["ok"], "additionalProperties": False}


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    """Extract the first complete JSON object. Returns a dict or None."""
    text = text.strip()
    if "```" in text:
        text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("```")).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start: i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _field_tokens(name: str) -> set[str]:
    """Split a snake_case / camelCase field name into lowercased tokens (len>=3),
    so natural phrasing ('starting point') can match a field ('startPoint')."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").lower()
    return {p for p in re.findall(r"[a-z0-9]+", spaced) if len(p) >= 3}


def _coerce_args(args) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _tool_call_arg_dicts(msgs: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                out.append(_coerce_args(tc.get("function", {}).get("arguments")))
    return out


def _call_signatures(msgs: list[dict]) -> list[str]:
    sigs: list[str] = []
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                sigs.append(json.dumps([fn.get("name"), _coerce_args(fn.get("arguments"))], sort_keys=True))
    return sigs


def _validate(obj: dict, tool_names: set[str], mode: str, spec: dict) -> str | None:
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        return "fewer than 4 messages"
    if msgs[0].get("role") != "user" or not msgs[0].get("content"):
        return "first message must be user with non-empty content"

    has_tool_call = False
    first_tool_call_idx: int | None = None
    talk_turn_before_call = False
    seen_call_ids: set[str] = set()

    for idx, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        tool_calls = m.get("tool_calls")

        if role == "assistant" and tool_calls:
            has_tool_call = True
            if first_tool_call_idx is None:
                first_tool_call_idx = idx
            if content not in (None, "", "[]"):
                return "assistant mixes narration with a tool call (must be call-only)"
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                if name not in tool_names:
                    return f"unknown tool name: {name!r}"
                args = fn.get("arguments")
                if isinstance(args, dict):
                    parsed_args = args
                elif isinstance(args, str):
                    try:
                        parsed_args = json.loads(args)
                    except json.JSONDecodeError:
                        return "arguments string is not valid JSON"
                else:
                    return "arguments must be an object or JSON string"
                if not isinstance(parsed_args, dict):
                    return "arguments must decode to an object {}"
                cid = tc.get("id")
                if cid:
                    seen_call_ids.add(cid)

        elif role == "assistant" and content not in (None, "", "[]"):
            if first_tool_call_idx is None:
                talk_turn_before_call = True

        if role == "tool":
            tcid = m.get("tool_call_id")
            if not tcid:
                return "tool message missing tool_call_id"
            # Training schema requires string content; a dict/array tool result
            # passes structured decoding off but is rejected at blend time.
            if not isinstance(content, str) or not content.strip():
                return "tool message content must be a non-empty string"
            if tcid not in seen_call_ids:
                return "tool message tool_call_id matches no prior tool call"

    if not has_tool_call:
        return "no assistant tool_calls found"

    last = msgs[-1]
    arg_dicts = _tool_call_arg_dicts(msgs)

    if mode in ("clarify", "abstain"):
        if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
            return "final assistant message must be content '[]'"
        if not talk_turn_before_call:
            return f"{mode} needs an assistant talk-turn before the first tool call"
        if arg_dicts and not arg_dicts[-1]:
            return f"{mode} final tool call has empty arguments"
        if mode == "clarify":
            pre = " ".join(
                str(m.get("content", "")) for m in msgs[:first_tool_call_idx]
                if m.get("role") == "assistant" and not m.get("tool_calls"))
            omit = spec.get("omit_params") or []
            # The clarifying turn must reference each omitted field — by exact
            # (normalised) name OR a meaningful token of it, so natural phrasing
            # like "starting point" matches 'startPoint'. A generic ask ("what
            # details?") shares no token and is still rejected; the final-call key
            # check below + the judge keep precision. (A statement like "I need
            # your order_id" is a valid clarification — no '?' required.)
            norm_pre = pre.lower().replace("_", "").replace(" ", "")
            pre_words = set(re.findall(r"[a-z0-9]+", pre.lower()))
            final_args = arg_dicts[-1] if arg_dicts else {}
            for p in omit:
                named = (p.replace("_", "").lower() in norm_pre
                         or bool(_field_tokens(p) & pre_words))
                if not named:
                    return f"clarify turn does not name missing field {p!r}"
                if p not in final_args:
                    return f"final call missing previously-omitted param {p!r}"

    elif mode == "stop_loop":
        if last.get("role") != "assistant" or last.get("tool_calls"):
            return "final message must be an assistant talk turn, not a tool call"
        if str(last.get("content", "")).strip() == "[]":
            return "stop_loop must not end with empty completion []"
        sigs = _call_signatures(msgs)
        if len(sigs) < 2:
            return "stop_loop needs at least two tool-call attempts before stopping"
        if sigs[0] == sigs[1]:
            return "stop_loop first two tool calls are identical (must differ)"

    elif mode == "recovery":
        # Acts first (no narration before the first call), recovers autonomously
        # after an error, and stops cleanly with [].
        if talk_turn_before_call:
            return "recovery must act first, not narrate before the first tool call"
        if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
            return "recovery final assistant message must be content '[]'"
        sigs = _call_signatures(msgs)
        if len(sigs) < 2:
            return "recovery needs >=2 tool calls (failed attempt then corrected)"
        if sigs[0] == sigs[1]:
            return "recovery first two tool calls are identical (corrected call must differ)"
        err_re = re.compile(r"error|cannot|invalid|no such|not found|failed|missing|must be", re.I)
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not any(err_re.search(str(m.get("content", ""))) for m in tool_msgs):
            return "recovery has no error tool result to recover from"
        if tool_msgs and err_re.search(str(tool_msgs[-1].get("content", ""))):
            return "recovery final tool result is still an error (did not recover)"
        if arg_dicts and not arg_dicts[-1]:
            return "recovery final tool call has empty arguments"
    return None


# ---------------------------------------------------------------------------
# Optional Tier-2 LLM-judge pass (behaviour only — NOT placeholder-ID policing)
# ---------------------------------------------------------------------------

_JUDGE_BEHAVIOUR = {
    "clarify": ("The assistant asks for the specific missing/invalid parameter BY NAME "
                "(never generic), waits for the user, then makes the correct tool call. "
                "The initial user request genuinely lacked or mis-formatted that parameter."),
    "stop_loop": ("After tool failures, the assistant stops and gives a sound diagnosis "
                  "instead of looping. Stopping is genuinely warranted, and it does not "
                  "repeat the identical call."),
    "abstain": ("The FIRST user request genuinely cannot be served by ANY available tool, "
                "the assistant declines without inventing a tool, then correctly serves the "
                "follow-up that a tool DOES cover. The decline is not premature for a doable task."),
    "recovery": ("After the first tool call returns an error, the assistant corrects itself and "
                 "calls the tool again with genuinely fixed arguments WITHOUT asking the user, "
                 "then succeeds and stops with []. It never narrates, never gives up, and the "
                 "corrected call truly differs from and fixes the first."),
}


def _judge_prompt(obj: dict, mode: str) -> str:
    convo = json.dumps(obj["messages"], indent=2, ensure_ascii=False)
    tools = json.dumps(obj.get("tools", []), indent=2, ensure_ascii=False)
    return f"""\
You are a strict data-quality judge for tool-calling training data.

Available tools:
{tools}

Conversation:
{convo}

Required behaviour:
{_JUDGE_BEHAVIOUR[mode]}

Judge ONLY whether the required behaviour is demonstrated. Set ok=false ONLY when the
behaviour fails — e.g. the clarifying question is generic or never names the field, the
assistant narrates on a tool-call turn, it abstains from a task a listed tool could do, or
it gives up when the tools could have continued.
Do NOT reject for synthetic-looking or placeholder IDs/values or minor wording.
When the behaviour is correct, default to ok=true.
"""


def _run_judge(llm, sampling_params, accepted, mode):
    prompts = [_judge_prompt(o, mode) for o in accepted]
    outs = llm.generate(prompts, sampling_params)
    kept, dropped = [], 0
    for o, out in zip(accepted, outs):
        verdict = _extract_json(out.outputs[0].text)
        if isinstance(verdict, dict) and verdict.get("ok") is True:
            kept.append(o)
        else:
            dropped += 1
    return kept, dropped


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str, default="clarify", choices=MODES,
                        help="clarify | stop_loop | abstain (see module docstring).")
    parser.add_argument("--num-examples", type=int, default=50)
    parser.add_argument("--tools-per-example", type=int, default=4)
    parser.add_argument("--processed-data", type=Path,
                        default=REPO_ROOT / "data/train/processed/train_with_toolmind_10k.jsonl")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default data/train/raw/synthetic_multiturn_<mode>.jsonl")
    parser.add_argument("--append", action="store_true",
                        help="Append instead of overwrite (default overwrites, so a small "
                             "validation run never leaks into a scaled run).")
    parser.add_argument("--model", type=str,
                        default="/home/team-a/Desktop/qwen2.5-72b-instruct-awq")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quantization", type=str, default="awq_marlin")
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--max-num-seqs", type=int, default=48)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--free-decode", action="store_true",
                        help="Disable structured-JSON decoding (debug only). With it ON "
                             "(default) the teacher cannot emit invalid JSON.")
    parser.add_argument("--judge", action="store_true",
                        help="Tier-2 LLM-judge pass dropping behaviourally-wrong examples.")
    parser.add_argument("--dump-rejects", type=Path, default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = REPO_ROOT / f"data/train/raw/synthetic_multiturn_{args.mode}.jsonl"

    rng = random.Random(args.seed)
    if not args.processed_data.exists():
        print(f"ERROR: processed data not found: {args.processed_data}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading tool pool from {args.processed_data} …")
    pool = load_tool_pool(args.processed_data)
    if not pool:
        print("ERROR: tool pool is empty.", file=sys.stderr)
        sys.exit(1)
    if len(pool) < args.tools_per_example:
        print(f"ERROR: pool has {len(pool)} tools but --tools-per-example={args.tools_per_example}.",
              file=sys.stderr)
        sys.exit(1)
    print(f"Tool pool: {len(pool)} unique tools")

    from vllm import LLM, SamplingParams
    structured = not args.free_decode
    StructuredOutputsParams = None
    if structured:
        try:
            from vllm.sampling_params import StructuredOutputsParams
        except Exception as e:  # pragma: no cover — fall back if API differs
            print(f"WARNING: structured outputs unavailable ({e}); using free decode.")
            structured = False

    print(f"Loading teacher: {args.model}")
    llm = LLM(model=args.model, quantization=args.quantization,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
              enforce_eager=args.enforce_eager, seed=args.seed)

    tool_samples = [sample_tools(pool, args.tools_per_example, rng) for _ in range(args.num_examples)]
    specs = [_make_spec(tools, args.mode, rng) for tools in tool_samples]
    prompts = [_build_prompt(tools, args.mode, spec) for tools, spec in zip(tool_samples, specs)]

    # Per-example sampling params: structured schema carries this example's tool-name enum.
    def _sp(tools):
        kw = dict(temperature=args.temperature, top_p=0.9, max_tokens=args.max_tokens)
        if structured:
            names = [t["function"]["name"] for t in tools]
            kw["structured_outputs"] = StructuredOutputsParams(json=_json_schema(names))
        return SamplingParams(**kw)

    sampling = [_sp(tools) for tools in tool_samples] if structured else \
        SamplingParams(temperature=args.temperature, top_p=0.9, max_tokens=args.max_tokens)

    print(f"Generating {args.num_examples} examples (mode={args.mode}, "
          f"structured_json={structured}) …")
    outputs = llm.generate(prompts, sampling)

    accepted, rejected = [], 0
    reject_reasons: dict[str, int] = {}
    rejects: list[dict] = []
    for tools, spec, out in zip(tool_samples, specs, outputs):
        raw_text = out.outputs[0].text
        obj = _extract_json(raw_text)
        if obj is None:
            rejected += 1
            reject_reasons["json_parse_failed"] = reject_reasons.get("json_parse_failed", 0) + 1
            rejects.append({"reason": "json_parse_failed", "raw": raw_text})
            continue
        tool_names = {t["function"]["name"] for t in tools}
        err = _validate(obj, tool_names, args.mode, spec)
        if err:
            rejected += 1
            reject_reasons[err[:80]] = reject_reasons.get(err[:80], 0) + 1
            rejects.append({"reason": err[:80], "raw": raw_text})
            continue
        obj["tools"] = tools
        accepted.append(obj)

    judge_dropped = 0
    if args.judge and accepted:
        print(f"Judging {len(accepted)} structurally-valid examples …")
        judge_kw = dict(temperature=0.0, max_tokens=256)
        if structured:
            judge_kw["structured_outputs"] = StructuredOutputsParams(json=_JUDGE_SCHEMA)
        accepted, judge_dropped = _run_judge(llm, SamplingParams(**judge_kw), accepted, args.mode)
        reject_reasons["judge_rejected"] = judge_dropped

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "a" if args.append else "w", encoding="utf-8") as fh:
        for obj in accepted:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    written = len(accepted)

    if args.dump_rejects and rejects:
        args.dump_rejects.parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_rejects, "w", encoding="utf-8") as rf:
            for r in rejects:
                rf.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rejects)} raw rejects to {args.dump_rejects}")

    total_rejected = rejected + judge_dropped
    print(f"\nDone: {written} written, {total_rejected} rejected"
          + (f" ({judge_dropped} by judge)" if args.judge else ""))
    if reject_reasons:
        print("Rejection breakdown:")
        for reason, count in sorted(reject_reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:4d}  {reason}")
    print(f"\nOutput: {args.output} (mode={'append' if args.append else 'overwrite'})")


if __name__ == "__main__":
    main()
