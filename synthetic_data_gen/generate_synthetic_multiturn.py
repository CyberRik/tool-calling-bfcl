"""Generate multi-turn tool-calling examples that target measured eval failures.

Three modes, each aimed at a specific BFCL / TauBench failure bucket:
  clarify   -> INVALID_PARAMETER: ask for the named missing field, then call.
  stop_loop -> INFINITE_LOOP: two failed attempts, then a clean diagnosis/stop.
  abstain   -> BFCL multi_turn_miss_func: decline an unsupported ask, then act.

The unifying behaviour we teach: ACT when you can (emit ONLY the tool call, never
narrate), ask MINIMALLY when you can't.

Key design point: instead of leaving "which tool / which required param is
missing / which sub-type / which domain" to the teacher's whim, the SCRIPT
pre-selects them and injects them into the prompt. That makes the EXP4 coverage
quotas (50/30/20 sub-types, domain spread) actually hold, and lets the validator
verify behaviour (e.g. the clarifying turn names the field that was omitted, and
the final call fills it in) rather than only structure.

Tools are sampled from existing processed training data so generated examples are
domain-aligned with the training distribution. Output is in OpenAI-chat format;
the standard preprocess pipeline normalises it from there.

Usage (run from repo root):
    python synthetic_data_gen/generate_synthetic_multiturn.py \\
        --mode clarify --num-examples 100 --enforce-eager \\
        --dump-rejects runtime/mt_clarify_rejects.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Allow importing sibling module without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_sampler import load_tool_pool, sample_tools

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Coverage controls (EXP4 spec)
# ---------------------------------------------------------------------------

MODES = ("clarify", "stop_loop", "abstain")

DOMAINS = ("ecommerce", "travel", "banking", "subscriptions", "CRM", "support systems")

# clarify sub-type quotas: 50% single missing param, 30% multiple, 20% invalid.
CLARIFY_SUBTYPES = (("single", 0.50), ("multiple", 0.30), ("invalid", 0.20))


# Shared rule block injected into every prompt — this is the behavioural core.
# Includes the [] completion sentinel rule — do NOT use for stop_loop, which
# must end with a diagnosis turn instead.
_ACT_RULES = """\
Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a
  string, and do NOT escape the inner quotes.
- CRITICAL: any assistant message that makes a tool call must contain ONLY the
  tool_calls — no "content", no explanation, no narration. The model must ACT,
  not describe the action.
- Any tool result "content" must be a SHORT plain-text string (one sentence, no
  large or nested JSON). Keep the whole object well under 1500 tokens.
- The final assistant message must be exactly {{"role": "assistant", "content": "[]"}}.
- Do not add any keys beyond those shown."""

# Same rules minus the [] sentinel — used for stop_loop where the conversation
# ends with an explicit diagnosis turn, not the empty completion marker.
_ACT_RULES_NO_SENTINEL = """\
Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a
  string, and do NOT escape the inner quotes.
- CRITICAL: any assistant message that makes a tool call must contain ONLY the
  tool_calls — no "content", no explanation, no narration. The model must ACT,
  not describe the action.
- Any tool result "content" must be a SHORT plain-text string (one sentence, no
  large or nested JSON). Keep the whole object well under 1500 tokens.
- Do not add any keys beyond those shown."""


# ---------------------------------------------------------------------------
# Per-example spec: pre-select tool / params / sub-type / domain in code so
# the coverage quotas hold and the validator can check behaviour.
# ---------------------------------------------------------------------------

def _required_params(tool: dict) -> list[str]:
    """Required param names that actually exist in the tool's properties."""
    fn = tool.get("function", {}) or {}
    params = fn.get("parameters", {}) or {}
    props = params.get("properties", {}) or {}
    req = params.get("required", []) or []
    return [r for r in req if r in props]


def _all_params(tool: dict) -> list[str]:
    fn = tool.get("function", {}) or {}
    params = fn.get("parameters", {}) or {}
    return list((params.get("properties", {}) or {}).keys())


def _weighted_choice(weighted: tuple[tuple[str, float], ...], rng: random.Random) -> str:
    r = rng.random()
    cum = 0.0
    for name, w in weighted:
        cum += w
        if r <= cum:
            return name
    return weighted[-1][0]


def _pick_target(tools: list[dict], rng: random.Random, *, need_required: bool):
    """Pick a target tool. For clarify, prefer one with required params so the
    'missing required parameter' premise is genuinely true."""
    if need_required:
        with_req = [t for t in tools if _required_params(t)]
        if with_req:
            t = rng.choice(with_req)
            return t, _required_params(t)
    t = rng.choice(tools)
    return t, _required_params(t)


def _make_spec(tools: list[dict], mode: str, rng: random.Random) -> dict:
    """Decide tool / params / sub-type / domain for one example."""
    spec: dict = {"domain": rng.choice(DOMAINS)}

    if mode == "clarify":
        target, req = _pick_target(tools, rng, need_required=True)
        # Fall back to any property if the chosen tool declares no required set.
        if not req:
            req = _all_params(target)[:1]
        subtype = _weighted_choice(CLARIFY_SUBTYPES, rng)
        if subtype == "multiple" and len(req) >= 2:
            omit = rng.sample(req, 2)
        else:
            # Can't do "multiple" without >=2 required params; degrade to single.
            if subtype == "multiple":
                subtype = "single"
            omit = [rng.choice(req)] if req else []
        spec.update(target_tool=target["function"]["name"], subtype=subtype,
                    omit_params=omit)

    elif mode in ("abstain", "stop_loop"):
        target, _ = _pick_target(tools, rng, need_required=False)
        spec["target_tool"] = target["function"]["name"]

    return spec


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _clarify_behaviour(spec: dict) -> str:
    target = spec["target_tool"]
    omit = spec["omit_params"]
    subtype = spec["subtype"]
    if not omit:
        # No declared params to omit — fall back to the generic instruction.
        return ("The user's initial request must omit a required parameter of "
                f"\"{target}\". The assistant must ask for that exact field by name.")
    if subtype == "single":
        p = omit[0]
        return (f"SUB-TYPE: single missing parameter. The user's first request must "
                f"OMIT the required parameter '{p}'. The assistant's clarifying turn "
                f"must ask for '{p}' by name (use the exact field name '{p}'). After "
                f"the user supplies it, the assistant calls \"{target}\" with '{p}' "
                f"filled in.")
    if subtype == "multiple":
        plist = ", ".join(f"'{p}'" for p in omit)
        return (f"SUB-TYPE: multiple missing parameters. The user's first request must "
                f"OMIT the required parameters {plist}. The assistant must ask for ALL "
                f"of them by name (use the exact field names {plist}). After the user "
                f"supplies them, the assistant calls \"{target}\" with {plist} filled in.")
    # invalid
    p = omit[0]
    return (f"SUB-TYPE: invalid parameter correction. The user's first request must "
            f"provide an INVALID value for the required parameter '{p}' (wrong type or "
            f"format — e.g. letters where a numeric ID is expected). The assistant must "
            f"point out that '{p}' is invalid and state what a valid '{p}' looks like. "
            f"After the user corrects it, the assistant calls \"{target}\" with a valid "
            f"'{p}'.")


def _build_prompt(tools: list[dict], mode: str, spec: dict) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    header = (
        "You are an expert training-data generator for tool-calling AI systems.\n\n"
        f"Available tools:\n{tools_json}\n"
    )
    domain = spec["domain"]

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
2. Assistant asks ONE short, specific clarifying question. It MUST name the exact field(s). It must NOT guess the value or call the tool yet. Never use generic clarification.
3. User replies with the required/corrected value(s).
4. Assistant issues the "{target}" tool call with complete, correct arguments.
5. Tool returns a realistic success result (use realistic IDs/values, not placeholders like "12345").
6. Assistant outputs the literal string [] to signal completion.

{_ACT_RULES}

Now produce the conversation as ONE JSON object in EXACTLY this shape. Replace every
<...> placeholder with realistic content. Output the JSON object ONLY — start with {{,
end with }}, no markdown, no prose, and do NOT write any additional rules:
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
3. Tool returns a realistic error message or indicates missing information.
4. Assistant tries ONCE more with DIFFERENT arguments (the second call must NOT be identical to the first).
5. Tool returns another error or the same failure.
6. Assistant EXPLICITLY NOTICES the failure and stops. It must diagnose the issue — use phrases like "I cannot continue without X", "This request cannot be completed using the available tools", or "I have already attempted this action and it failed". It must then either ask the user for new information, suggest an alternative, explain the limitation, or stop cleanly. Stopping must be genuinely warranted — do NOT give up on a task the tools could actually complete.
7. The final assistant message must be a plain text diagnosis. It must NOT be a tool call and must NOT be the empty string "[]".

{_ACT_RULES_NO_SENTINEL}
- The final assistant message must NOT contain any tool calls and must NOT be "[]".

Now produce the conversation as ONE JSON object in EXACTLY this shape. Replace every
<...> placeholder with realistic content. Output the JSON object ONLY — start with {{,
end with }}, no markdown, no prose, and do NOT write any additional rules:
{{
  "messages": [
    {{"role": "user", "content": "<realistic user request>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "{target}", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<first error message>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_1", "type": "function", "function": {{"name": "<same or related tool>", "arguments": {{"<param>": "<DIFFERENT value>"}}}}}}]}},
    {{"role": "tool", "content": "<second error or same failure>", "tool_call_id": "call_1"}},
    {{"role": "assistant", "content": "<explicit diagnosis: names the failure, stops, and either asks for info / suggests alternative / explains limitation>"}}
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
5. Tool returns a realistic success result.
6. Assistant outputs the literal string [] to signal completion.

{_ACT_RULES}
- The first assistant turn must NOT call any tool and must NOT invent a tool name.

Now produce the conversation as ONE JSON object in EXACTLY this shape. Replace every
<...> placeholder with realistic content. Output the JSON object ONLY — start with {{,
end with }}, no markdown, no prose, and do NOT write any additional rules:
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
    raise ValueError(f"unknown mode: {mode!r}")


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    """Extract the first complete JSON object from LLM output.

    Handles models that wrap output in markdown fences or add prose before
    the JSON object. Returns a dict, or None if no JSON object is found.
    """
    text = text.strip()
    # Strip markdown fences
    if "```" in text:
        text = "\n".join(
            line for line in text.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    # Try the whole string first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Find first '{' and walk brackets to find the matching '}'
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

def _coerce_args(args) -> dict:
    """Return a tool-call arguments value as a dict (best effort)."""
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
    """Arguments dicts for every assistant tool call, in order."""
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
                sigs.append(json.dumps([fn.get("name"), _coerce_args(fn.get("arguments"))],
                                       sort_keys=True))
    return sigs


def _validate(obj: dict, tool_names: set[str], mode: str, spec: dict) -> str | None:
    """Return None if the example is valid (structurally + behaviourally), else
    an error string."""
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        return "fewer than 4 messages"
    if msgs[0].get("role") != "user" or not msgs[0].get("content"):
        return "first message must be user with non-empty content"

    has_tool_call = False
    first_tool_call_idx: int | None = None
    # A "talk" turn = assistant message with text content and no tool_calls,
    # excluding the trailing "[]" completion sentinel.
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
            # ACT-DON'T-NARRATE: an action turn must be call-only. Mixed
            # content+tool_calls is the exact eval failure we are training away.
            if content not in (None, "", "[]"):
                return "assistant mixes narration with a tool call (must be call-only)"
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                if name not in tool_names:
                    return f"unknown tool name: {name!r}"
                # Accept arguments as a real JSON object (preferred) or a
                # JSON-encoded string (legacy). _convert_openai_chat dumps dicts.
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
            if content is None:
                return "tool message missing content"
            # The tool result must answer a call the assistant actually made,
            # else preprocessing/masking pairs the wrong turns.
            if tcid not in seen_call_ids:
                return "tool message tool_call_id matches no prior tool call"

    if not has_tool_call:
        return "no assistant tool_calls found"

    last = msgs[-1]
    arg_dicts = _tool_call_arg_dicts(msgs)

    if mode in ("clarify", "abstain"):
        # Completion sentinel: BFCL convention, and preprocess expects it.
        if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
            return "final assistant message must be content '[]'"
        if not talk_turn_before_call:
            return f"{mode} needs an assistant talk-turn before the first tool call"
        # The final (task-completing) call must carry real arguments.
        if arg_dicts and not arg_dicts[-1]:
            return f"{mode} final tool call has empty arguments"

        if mode == "clarify":
            # Collect assistant talk-turns before the first tool call.
            pre = " ".join(
                str(m.get("content", "")) for m in msgs[:first_tool_call_idx]
                if m.get("role") == "assistant" and not m.get("tool_calls")
            )
            if "?" not in pre:
                return "clarify clarifying turn is not a question"
            omit = spec.get("omit_params") or []
            # Behavioural check: the clarifying turn must name the omitted field(s),
            # and the final call must fill them. Normalise (drop _/space) so
            # "order_id" matches "order id".
            norm_pre = pre.lower().replace("_", "").replace(" ", "")
            final_args = arg_dicts[-1] if arg_dicts else {}
            for p in omit:
                if p.replace("_", "").lower() not in norm_pre:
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
    return None


# ---------------------------------------------------------------------------
# Optional Tier-2 LLM-judge pass (behavioural quality the validator can't check)
# ---------------------------------------------------------------------------

_JUDGE_BEHAVIOUR = {
    "clarify": ("The assistant asks for the specific missing/invalid parameter BY NAME "
                "(never generic), waits for the user, then makes the correct tool call. "
                "The initial user request genuinely lacked or mis-formatted that parameter."),
    "stop_loop": ("After tool failures, the assistant stops and gives a sound diagnosis "
                  "instead of looping. Stopping is genuinely warranted (the tools really "
                  "cannot complete it), and it does not repeat the identical call."),
    "abstain": ("The FIRST user request genuinely cannot be served by ANY available tool, "
                "the assistant declines without inventing a tool, then correctly serves the "
                "follow-up that a tool DOES cover. The decline is not premature for a doable task."),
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

Judge ONLY whether the required behaviour is demonstrated. Answer ONLY with a JSON
object: {{"ok": true, "reason": "<short>"}} or {{"ok": false, "reason": "<short>"}}.
Set ok=false ONLY when the behaviour fails — e.g. the clarifying question is generic
or never names the missing field, the assistant narrates on a tool-call turn, it
abstains from a task a listed tool could actually do, or it gives up when the tools
could have continued.
Do NOT reject for synthetic-looking or placeholder IDs/values, sequential numbers,
example domains, or minor wording — those are perfectly acceptable in training data.
When the behaviour is correct, default to ok=true.
"""


def _run_judge(llm, sampling_cls, accepted: list[dict], mode: str) -> tuple[list[dict], int]:
    """Return (kept, dropped). Drops examples the judge marks ok=false."""
    prompts = [_judge_prompt(o, mode) for o in accepted]
    sp = sampling_cls(temperature=0.0, max_tokens=256)
    outs = llm.generate(prompts, sp)
    kept: list[dict] = []
    dropped = 0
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
                        help="Which failure mode to target: clarify (ask for the "
                             "named missing param, then call), stop_loop (two "
                             "failed attempts, then diagnose/stop), abstain "
                             "(decline an unsupported ask, then act).")
    parser.add_argument("--num-examples", type=int, default=50,
                        help="Number of examples to generate.")
    parser.add_argument("--tools-per-example", type=int, default=4,
                        help="Tools shown to the teacher per prompt.")
    parser.add_argument(
        "--processed-data", type=Path,
        default=REPO_ROOT / "data/train/processed/train_with_toolmind_10k.jsonl",
        help="Processed JSONL from which to sample real tool schemas.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output file. Defaults to "
             "data/train/raw/synthetic_multiturn_<mode>.jsonl so modes don't mix.",
    )
    parser.add_argument(
        "--append", action="store_true",
        help="Append to the output file instead of overwriting. Default is to "
             "overwrite, so a fresh run never mixes with a previous run's rows "
             "(e.g. small validation rows leaking into the scaled batch).",
    )
    parser.add_argument(
        "--model", type=str,
        default="/home/team-a/Desktop/qwen2.5-72b-instruct-awq",
        help="Path to the teacher model.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    # --- vLLM / GB10 (DGX Spark) tuning knobs ---------------------------------
    parser.add_argument("--quantization", type=str, default="awq_marlin",
                        help="awq_marlin is faster than plain awq on this model.")
    parser.add_argument("--max-model-len", type=int, default=12288,
                        help="Cap context to raise batched concurrency; multiturn "
                             "prompts carry 4 tool schemas + 1024 out tokens.")
    parser.add_argument("--max-num-seqs", type=int, default=48,
                        help="Concurrent sequences vLLM batches per step.")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Skip the ~5 min CUDA-graph capture (use for small "
                             "dev/test runs; omit for large batches).")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature. Higher = more diverse phrasing "
                             "(the EXP4 spec forbids template repetition at scale).")
    parser.add_argument("--max-tokens", type=int, default=3072,
                        help="Output token budget. Verbose tool outputs push the "
                             "6-message JSON past 2048 and truncate mid-object; the "
                             "prompt also caps tool results to short strings.")
    parser.add_argument("--judge", action="store_true",
                        help="Run a Tier-2 LLM-judge pass over structurally-valid "
                             "examples and drop ones that don't truly demonstrate "
                             "the target behaviour. Doubles generation cost.")
    parser.add_argument("--dump-rejects", type=Path, default=None,
                        help="If set, write raw rejected generations here for "
                             "diagnosis (one JSON object per line).")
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
        print("ERROR: tool pool is empty — check the processed data file.", file=sys.stderr)
        sys.exit(1)
    if len(pool) < args.tools_per_example:
        print(
            f"ERROR: pool has {len(pool)} tools but --tools-per-example={args.tools_per_example}.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"Tool pool: {len(pool)} unique tools")

    from vllm import LLM, SamplingParams  # imported late to keep startup fast when --help
    print(f"Loading teacher: {args.model}")
    llm = LLM(
        model=args.model,
        quantization=args.quantization,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
    )
    sampling_params = SamplingParams(temperature=args.temperature, top_p=0.9,
                                     max_tokens=args.max_tokens)

    # One prompt per example, each with a fresh random tool sample + spec.
    tool_samples = [
        sample_tools(pool, args.tools_per_example, rng)
        for _ in range(args.num_examples)
    ]
    specs = [_make_spec(tools, args.mode, rng) for tools in tool_samples]
    prompts = [_build_prompt(tools, args.mode, spec)
               for tools, spec in zip(tool_samples, specs)]

    print(f"Generating {args.num_examples} examples (mode={args.mode}) …")
    outputs = llm.generate(prompts, sampling_params)

    accepted: list[dict] = []
    rejected = 0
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
            bucket = err[:80]
            reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1
            rejects.append({"reason": bucket, "raw": raw_text})
            continue

        # Attach the tool specs so _convert_openai_chat sees a complete row.
        obj["tools"] = tools
        accepted.append(obj)

    judge_dropped = 0
    if args.judge and accepted:
        print(f"Judging {len(accepted)} structurally-valid examples …")
        accepted, judge_dropped = _run_judge(llm, SamplingParams, accepted, args.mode)
        reject_reasons["judge_rejected"] = judge_dropped

    args.output.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if args.append else "w"
    with open(args.output, file_mode, encoding="utf-8") as fh:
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
