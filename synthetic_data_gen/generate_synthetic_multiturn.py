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
# ---------------------------------------------------------------------------

def _build_prompt(tools: list[dict]) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    # We show a concrete structural template so the model can mirror it exactly.
    # Double-bracing {{ }} escapes the f-string so literal braces appear in output.
    return f"""\
You are an expert training-data generator for tool-calling AI systems.

Available tools:
{tools_json}

Generate ONE multi-turn conversation that demonstrates error recovery.
The conversation must follow this exact pattern:
1. User asks a task that requires calling exactly one of the tools above.
2. Assistant makes the call with a plausible but subtly wrong argument
   (wrong type, off-by-one value, typo in a required string, etc.).
3. Tool returns a realistic error message describing what went wrong.
4. Assistant self-corrects and retries with fixed arguments.
5. Tool returns a successful result (realistic JSON or confirmation string).
6. Assistant outputs the literal string [] to signal task completion.

Output ONLY a single valid JSON object — no markdown fences, no prose.
Use this exact structure:
{{
  "messages": [
    {{"role": "user", "content": "<realistic user request>"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_0", "type": "function", "function": {{"name": "<exact tool name from above>", "arguments": {{"<param>": "<wrong value>"}}}}}}]}},
    {{"role": "tool", "content": "<error message>", "tool_call_id": "call_0"}},
    {{"role": "assistant", "tool_calls": [{{"id": "call_1", "type": "function", "function": {{"name": "<same tool name>", "arguments": {{"<param>": "<corrected value>"}}}}}}]}},
    {{"role": "tool", "content": "<success result>", "tool_call_id": "call_1"}},
    {{"role": "assistant", "content": "[]"}}
  ]
}}

Hard requirements:
- "name" must exactly match one of the tool names listed above.
- "arguments" must be a plain JSON object, e.g. {{"param": "value"}} — NOT a
  string, and do NOT escape the inner quotes.
- The fix in call_1 must directly address the specific error from call_0.
- Do not add any keys beyond those shown.
"""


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

def _validate(obj: dict, tool_names: set[str]) -> str | None:
    """Return None if the example is structurally valid, else an error string."""
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4:
        return "fewer than 4 messages"
    if msgs[0].get("role") != "user" or not msgs[0].get("content"):
        return "first message must be user with non-empty content"

    has_tool_call = False
    for m in msgs:
        role = m.get("role")

        if role == "assistant" and m.get("tool_calls"):
            has_tool_call = True
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                if name not in tool_names:
                    return f"unknown tool name: {name!r}"
                # Accept arguments either as a real JSON object (preferred —
                # easy for the teacher) or a JSON-encoded string (legacy). The
                # _convert_openai_chat converter json.dumps() dict args anyway.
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

        if role == "tool":
            if not m.get("tool_call_id"):
                return "tool message missing tool_call_id"
            if m.get("content") is None:
                return "tool message missing content"

    if not has_tool_call:
        return "no assistant tool_calls found"
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--output", type=Path,
        default=REPO_ROOT / "data/train/raw/synthetic_multiturn.jsonl",
        help="Output file (appended to if it already exists).",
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
    prompts = [_build_prompt(tools) for tools in tool_samples]

    print(f"Generating {args.num_examples} examples …")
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
            err = _validate(obj, tool_names)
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
