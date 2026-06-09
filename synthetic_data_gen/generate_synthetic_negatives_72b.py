"""Generate negative examples — queries that must NOT trigger a tool call.

Each example shows the model correctly answering from general knowledge
or politely declining when the available tools are irrelevant to the
user's request. This teaches precision: the model learns when NOT to call.

Tools are sampled from existing processed training data so the "wrong
tool" context is realistic rather than artificial.

Output is appended to data/train/raw/synthetic_negatives.jsonl in
OpenAI-chat format, ready for the standard preprocess_data.py pipeline.

Usage (run from repo root):
    python synthetic_data_gen/generate_synthetic_negatives_72b.py \\
        --num-examples 50 \\
        --tools-per-example 3 \\
        --processed-data data/train/processed/train_with_toolmind_10k.jsonl \\
        --output data/train/raw/synthetic_negatives.jsonl \\
        --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_sampler import load_tool_pool, sample_tools

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

# Rotating category hints force topical diversity. Without this, the teacher
# fixates on whatever single example is in the prompt (it will literally emit
# "What is the boiling point of water?" every time), producing near-duplicate
# rows that are worthless as training data.
NEGATIVE_CATEGORIES = [
    "a general science or nature fact question",
    "a creative writing request (a short poem, haiku, or micro-story)",
    "a multi-step arithmetic or math word problem",
    "a history or geography question",
    "a cooking, baking, or recipe question",
    "a language question (a definition, etymology, or translation)",
    "casual small talk or an opinion/preference question",
    "a personal-advice or how-to-in-real-life question",
    "a philosophy, ethics, or 'what would happen if' thought experiment",
    "an explanation of a concept (science, tech, or culture) in plain words",
    "a sports, music, film, or pop-culture trivia question",
    "a riddle, brain-teaser, or word game",
]


def _build_prompt(tools: list[dict], category: str) -> str:
    tools_json = json.dumps(tools, indent=2, ensure_ascii=False)
    return f"""\
You are an expert training-data generator for tool-calling AI systems.

Available tools:
{tools_json}

Generate ONE conversation where the user asks something that CANNOT be
answered using any of the tools above. For THIS example, the user's query
must be: {category}.

Invent a fresh, specific question of that kind — do not reuse a generic
textbook example. The query must be clearly unrelated to what the listed
tools do.

The assistant must respond in plain text only — either answering from
general knowledge or politely explaining the tools are not relevant.
The assistant must NOT call any tool.

Output ONLY a single valid JSON object — no markdown fences, no prose.
{{
  "messages": [
    {{"role": "user", "content": "<out-of-domain query>"}},
    {{"role": "assistant", "content": "<plain text response — no tool calls>"}}
  ]
}}

Hard requirements:
- The query must be clearly unrelated to what the listed tools do.
- The assistant content must be plain text with no function call syntax.
- Do not add any keys beyond those shown.
"""


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if "```" in text:
        text = "\n".join(
            line for line in text.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    try:
        return json.loads(text)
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
                    return json.loads(text[start: i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(obj: dict) -> str | None:
    """Return None if valid, or an error string describing the problem."""
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return "need at least 2 messages"
    if msgs[0].get("role") != "user" or not msgs[0].get("content"):
        return "first message must be user with non-empty content"
    last = msgs[-1]
    if last.get("role") != "assistant":
        return "last message must be assistant"
    if last.get("tool_calls"):
        return "negative example must not contain tool_calls"
    if not last.get("content"):
        return "assistant content is empty"
    # Sanity check: content should not look like a BFCL tool call
    content = last["content"].strip()
    if content.startswith("[") and "(" in content:
        return "assistant content looks like a tool call — rejected"
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-examples", type=int, default=50,
                        help="Number of negative examples to generate.")
    parser.add_argument("--tools-per-example", type=int, default=3,
                        help="Tools shown per prompt (the 'wrong' context).")
    parser.add_argument(
        "--processed-data", type=Path,
        default=REPO_ROOT / "data/train/processed/train_with_toolmind_10k.jsonl",
        help="Processed JSONL from which to sample real tool schemas.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "data/train/raw/synthetic_negatives.jsonl",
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
    parser.add_argument("--max-model-len", type=int, default=8192,
                        help="Cap context to raise batched concurrency; these "
                             "prompts are short (3 tools + 512 out tokens).")
    parser.add_argument("--max-num-seqs", type=int, default=64,
                        help="Concurrent sequences vLLM batches per step.")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Skip the ~5 min CUDA-graph capture (use for small "
                             "dev/test runs; omit for large batches).")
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

    from vllm import LLM, SamplingParams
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
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=512)

    tool_samples = [
        sample_tools(pool, args.tools_per_example, rng)
        for _ in range(args.num_examples)
    ]
    # Rotate category hints (cycling) so the generated queries stay diverse
    # rather than collapsing onto a single example.
    categories = [
        NEGATIVE_CATEGORIES[i % len(NEGATIVE_CATEGORIES)]
        for i in range(args.num_examples)
    ]
    rng.shuffle(categories)
    prompts = [
        _build_prompt(tools, cat)
        for tools, cat in zip(tool_samples, categories)
    ]

    print(f"Generating {args.num_examples} examples …")
    outputs = llm.generate(prompts, sampling_params)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected = 0
    reject_reasons: dict[str, int] = {}

    with open(args.output, "a", encoding="utf-8") as fh:
        for tools, out in zip(tool_samples, outputs):
            raw_text = out.outputs[0].text
            obj = _extract_json(raw_text)
            if obj is None:
                rejected += 1
                bucket = "json_parse_failed"
                reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1
                continue

            err = _validate(obj)
            if err:
                rejected += 1
                bucket = err[:80]
                reject_reasons[bucket] = reject_reasons.get(bucket, 0) + 1
                continue

            # Attach the tools list in the correct OpenAI format
            obj["tools"] = tools
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            written += 1

    print(f"\nDone: {written} written, {rejected} rejected")
    if reject_reasons:
        print("Rejection breakdown:")
        for reason, count in sorted(reject_reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:4d}  {reason}")
    print(f"\nOutput: {args.output}")


if __name__ == "__main__":
    main()
