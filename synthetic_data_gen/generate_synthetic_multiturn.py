"""Generate multi-turn self-correction examples using a 72B teacher model.

Each example shows the full error-recovery loop:
  user request → wrong tool call → tool error → corrected call → success → []

Tools are sampled from existing processed training data so generated examples
are domain-aligned with the training distribution.

Output is appended to data/train/raw/synthetic_multiturn.jsonl in OpenAI-chat
format. The standard preprocess_data.py pipeline normalises it from there.

Usage (run from repo root):
    python synthetic_data_gen/generate_synthetic_multiturn.py \\
        --num-examples 100 \\
        --tools-per-example 4 \\
        --processed-data data/train/processed/train_with_toolmind_10k.jsonl \\
        --output data/train/raw/synthetic_multiturn.jsonl \\
        --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq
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
# Prompt construction
#
# Three modes, each targeting a weak BFCL multi-turn subset. The unifying
# behaviour we teach: ACT when you can (emit ONLY the tool call, never narrate),
# ask MINIMALLY when you can't. The repeated failure in eval was the model
# explaining the fix in prose instead of issuing the corrective call; every
# template below makes the action turns call-only.
# ---------------------------------------------------------------------------

MODES = ("clarify", "stop_loop", "abstain")

# Shared rule block injected into every prompt — this is the behavioural core.
_ACT_RULES = """\
Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a
  string, and do NOT escape the inner quotes.
- CRITICAL: any assistant message that makes a tool call must contain ONLY the
  tool_calls — no "content", no explanation, no narration. The model must ACT,
  not describe the action.
- The final assistant message must be exactly {{"role": "assistant", "content": "[]"}}.
- Do not add any keys beyond those shown."""


def _build_prompt(tools: list[dict], mode: str) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    header = (
        "You are an expert training-data generator for tool-calling AI systems.\n\n"
        f"Available tools:\n{tools_json}\n"
    )
    if mode == "clarify":
        return f"""\
{header}
Generate ONE multi-turn conversation about a MISSING REQUIRED PARAMETER.
Target domains: ecommerce, travel, banking, subscriptions, CRM, support systems.

Follow this exact pattern:
1. User asks a task that needs one of the tools above, but OMITS required parameters (or provides invalid ones).
2. Assistant asks ONE short, specific clarifying question. It MUST name the exact missing or invalid field. It must NOT guess the parameter or call the tool yet. Never use generic clarification.
3. User replies with the required value.
4. Assistant now issues the tool call with complete, correct arguments.
5. Tool returns a realistic success result.
6. Assistant outputs the literal string [] to signal completion.

Vary the missing information type:
- 50% single missing parameter
- 30% multiple missing parameters
- 20% invalid parameter correction (e.g. user gives letters but numbers are required)

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<request missing one required parameter>"}},
    {{"role": "assistant", "content": "<question explicitly naming the missing field(s)>"}},
    {{"role": "user", "content": "<supplies the missing/corrected value>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<tool>", "arguments": {{"<param>": "<complete value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}

{_ACT_RULES}
"""
    if mode == "stop_loop":
        return f"""\
{header}
Generate ONE multi-turn conversation demonstrating STOPPING AN INFINITE LOOP.
Target failure: The model keeps trying the same tool when it fails or hits a dead end.

Follow this exact pattern:
1. User asks a task that requires calling one of the tools.
2. Assistant makes the call.
3. Tool returns a realistic error message or indicates missing information.
4. Assistant EXPLICITLY NOTICES the failure and stops. It must diagnose the issue ("I cannot continue without X", "This request cannot be completed using available tools", or "I already attempted that action").
5. Assistant must either: ask the user for new information, suggest an alternative, explain the limitation, or stop cleanly.
6. The assistant MUST NOT make repeated identical tool calls or repeated apologies.

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<realistic user request>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<tool>", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<error message or missing info>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "<explicit diagnosis and stopping/asking for help>"}}
  ]
}}

{_ACT_RULES}
- The final assistant message must NOT contain any tool calls.
"""
    if mode == "abstain":
        return f"""\
{header}
Generate ONE multi-turn conversation where the assistant ABSTAINS from hallucinating a tool.
Target failure: User asks for unsupported action, and model hallucinates a tool call.

Follow this exact pattern:
1. User asks for something that NONE of the available tools can do.
2. Assistant explains the limitation and offers an alternative if possible. It must NOT fabricate or call a tool that isn't listed.
3. User follows up with a DIFFERENT request that one of the available tools DOES cover.
4. Assistant issues the appropriate tool call (call only).
5. Tool returns a realistic success result.
6. Assistant outputs the literal string [] to signal completion.

Output ONLY a single valid JSON object — no markdown fences, no prose:
{{
  "messages": [
    {{"role": "user", "content": "<request no available tool can satisfy>"}},
    {{"role": "assistant", "content": "<explains limitation and offers alternative>"}},
    {{"role": "user", "content": "<a request an available tool DOES cover>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<available tool>", "arguments": {{"<param>": "<value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}

{_ACT_RULES}
- The first assistant turn must NOT call any tool and must NOT invent a tool name.
"""
    raise ValueError(f"unknown mode: {mode!r}")


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    """Extract the first complete JSON object from LLM output.

    Handles models that wrap output in markdown fences or add prose before
    the JSON object.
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
        return json.loads(text)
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
                    return json.loads(text[start: i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(obj: dict, tool_names: set[str], mode: str) -> str | None:
    """Return None if the example is structurally valid, else an error string."""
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

        elif role == "assistant" and content not in (None, "", "[]"):
            if first_tool_call_idx is None:
                talk_turn_before_call = True

        if role == "tool":
            if not m.get("tool_call_id"):
                return "tool message missing tool_call_id"
            if content is None:
                return "tool message missing content"

    if not has_tool_call:
        return "no assistant tool_calls found"

    last = msgs[-1]
    if mode in ("clarify", "abstain"):
        # Completion sentinel: BFCL convention, and preprocess expects it.
        if last.get("role") != "assistant" or str(last.get("content", "")).strip() != "[]":
            return "final assistant message must be content '[]'"
        
        if not talk_turn_before_call:
            return f"{mode} needs an assistant talk-turn before the first tool call"
            
        if mode == "clarify":
            # The clarifying turn should be a short single question.
            ask = next(
                (m.get("content", "") for m in msgs
                 if m.get("role") == "assistant"
                 and m.get("content") not in (None, "", "[]")
                 and not m.get("tool_calls")),
                "",
            )
            if "?" not in ask:
                return "clarify clarifying turn is not a question"
    
    elif mode == "stop_loop":
        if last.get("role") != "assistant" or last.get("tool_calls"):
            return "final message must be an assistant talk turn, not a tool call"
        if last.get("content", "").strip() == "[]":
            return "stop_loop must not end with empty completion []"
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=str, default="clarify", choices=MODES,
                        help="Which multi-turn skill to target: recovery "
                             "(error->corrective call), miss_param (ask then "
                             "call), miss_func (decline absent tool, then act).")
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
        help="Output file (appended to). Defaults to "
             "data/train/raw/synthetic_multiturn_<mode>.jsonl so modes don't mix.",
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
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Output token budget. 6-message multiturn JSON can "
                             "exceed 1024 and get truncated mid-object.")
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
    sampling_params = SamplingParams(temperature=0.7, top_p=0.9,
                                     max_tokens=args.max_tokens)

    # One prompt per example, each with a fresh random tool sample
    tool_samples = [
        sample_tools(pool, args.tools_per_example, rng)
        for _ in range(args.num_examples)
    ]
    prompts = [_build_prompt(tools, args.mode) for tools in tool_samples]

    print(f"Generating {args.num_examples} examples (mode={args.mode}) …")
    outputs = llm.generate(prompts, sampling_params)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected = 0
    reject_reasons: dict[str, int] = {}
    rejects: list[dict] = []

    with open(args.output, "a", encoding="utf-8") as fh:
        for tools, out in zip(tool_samples, outputs):
            raw_text = out.outputs[0].text
            obj = _extract_json(raw_text)
            if obj is None:
                rejected += 1
                bucket = "json_parse_failed"
                reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1
                rejects.append({"reason": bucket, "raw": raw_text})
                continue

            tool_names = {t["function"]["name"] for t in tools}
            err = _validate(obj, tool_names, args.mode)
            if err:
                rejected += 1
                bucket = err[:80]
                reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1
                rejects.append({"reason": bucket, "raw": raw_text})
                continue

            # Attach the tool specs so _convert_openai_chat sees a complete row
            obj["tools"] = tools
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            written += 1

    if args.dump_rejects and rejects:
        args.dump_rejects.parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_rejects, "w", encoding="utf-8") as rf:
            for r in rejects:
                rf.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rejects)} raw rejects to {args.dump_rejects}")

    print(f"\nDone: {written} written, {rejected} rejected")
    if reject_reasons:
        print("Rejection breakdown:")
        for reason, count in sorted(reject_reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:4d}  {reason}")
    print(f"\nOutput: {args.output}")


if __name__ == "__main__":
    main()
