"""Build DPO preference pairs by programmatically corrupting ground-truth calls.

This is an OPTIONAL add-on for the Stage-2 DPO experiment. Nothing in the SFT
or eval path imports it; deleting this file removes the feature entirely.

Idea
----
The SFT model already imitates correct tool calls. DPO additionally *penalizes*
the failure modes we keep seeing in BFCL (argument hallucination, missing
required args, wrong-tool selection). For each training row we keep the
ground-truth assistant tool-call turn as ``chosen`` and synthesize a
``rejected`` turn that exhibits exactly one of those failures.

Why corrupt the *structured* tool_calls (not strings)
-----------------------------------------------------
The processed rows (e.g. ``train_with_toolmind_10k.jsonl``) carry structured
``tool_calls`` with a JSON ``arguments`` string. Corrupting that structure and
then re-rendering through the model's own tokenizer/chat-template guarantees the
``chosen``/``rejected`` strings are byte-for-byte the format the SFT model
actually emits (Qwen3 ``<tool_call>{json}</tool_call>`` XML, with the think
block the template injects). chosen and rejected then differ *only* in the
intended corruption — never in formatting noise.

Output format
-------------
Pre-rendered standard DPO triples (one JSON object per line)::

    {"prompt": "<rendered context + assistant generation prompt>",
     "chosen": "<rendered ground-truth completion incl. <|im_end|>>",
     "rejected": "<rendered corrupted completion incl. <|im_end|>>",
     "strategy": "drop_required_arg"}

Standard (already-rendered) format is used deliberately so TRL does not
re-apply a chat template — the prompt already contains the tool schemas and all
special tokens, so prompt/completion boundaries match SFT exactly.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Schema helpers (robust to the two tool-spec shapes seen in our data)
# ---------------------------------------------------------------------------

def _tool_name(tool: dict[str, Any]) -> Optional[str]:
    fn = tool.get("function") if isinstance(tool, dict) else None
    if isinstance(fn, dict):
        return fn.get("name")
    return None


def _schema_properties(tool: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Return (properties, required_set) for a tool, tolerating both shapes.

    Some rows use the OpenAI shape ``function.parameters.{properties,required}``;
    the ToolMind variant sometimes uses ``function.arguments`` instead. We look
    in both and fall back to empty structures when neither is present.
    """
    fn = tool.get("function", {}) if isinstance(tool, dict) else {}
    params = fn.get("parameters")
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        props = params["properties"]
        required = params.get("required") or []
        return props, set(r for r in required if isinstance(r, str))
    args = fn.get("arguments")
    if isinstance(args, dict):
        # ToolMind shape: arguments is itself the property map.
        return args, set()
    return {}, set()


def _build_name_pool(tools: list[dict[str, Any]]) -> list[str]:
    return [n for n in (_tool_name(t) for t in (tools or [])) if n]


# ---------------------------------------------------------------------------
# Corruption strategies — operate on a parsed arguments dict / call name
# ---------------------------------------------------------------------------

# A small, generic global fallback pool for swap_tool when a row has only one
# tool. These are intentionally plausible-but-unrelated function names.
_GLOBAL_NAME_POOL = [
    "get_weather", "search_web", "send_email", "list_files",
    "create_event", "translate_text", "get_stock_price", "book_flight",
]

_HALLUCINATED_KEYS = ["verbose", "limit", "format", "locale", "include_metadata", "max_results"]


def _corrupt_value(v: Any, rng: random.Random) -> Any:
    """Return an in-type but different value for v, or None if not corruptible."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 7
    if isinstance(v, float):
        return v + 1.5
    if isinstance(v, str):
        return (v + "_x") if v else "unexpected"
    return None


@dataclass
class _Corruption:
    tool_calls: list[dict[str, Any]]
    strategy: str


def corrupt_tool_calls(
    tool_calls: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    rng: random.Random,
) -> Optional[_Corruption]:
    """Produce a plausible-but-wrong variant of ``tool_calls``.

    Corrupts exactly one call (chosen at random) via one applicable strategy.
    Returns None when no strategy applies (caller skips the row). The returned
    tool_calls are a deep copy; the input is never mutated.
    """
    if not tool_calls:
        return None

    out = copy.deepcopy(tool_calls)
    idx = rng.randrange(len(out))
    call = out[idx]
    fn = call.get("function")
    if not isinstance(fn, dict):
        return None

    name = fn.get("name")
    raw_args = fn.get("arguments", "{}")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
    except (json.JSONDecodeError, ValueError, TypeError):
        args = {}
    if not isinstance(args, dict):
        args = {}

    # Resolve this call's schema (for schema-aware strategies).
    props: dict[str, Any] = {}
    required: set[str] = set()
    for t in tools or []:
        if _tool_name(t) == name:
            props, required = _schema_properties(t)
            break

    name_pool = [n for n in _build_name_pool(tools) if n != name]

    # Decide which strategies are applicable to THIS call.
    applicable: list[str] = []
    if args:
        applicable.append("drop_required_arg")
        # corrupt_value needs at least one corruptible value
        if any(_corrupt_value(v, rng) is not None for v in args.values()):
            applicable.append("corrupt_value")
    if name_pool or True:  # swap always possible via global pool
        applicable.append("swap_tool")
    applicable.append("hallucinate_arg")

    rng.shuffle(applicable)

    for strategy in applicable:
        if strategy == "drop_required_arg":
            # Prefer dropping a required arg; else any present arg.
            droppable = [k for k in args if k in required] or list(args.keys())
            if not droppable:
                continue
            victim = rng.choice(droppable)
            new_args = {k: v for k, v in args.items() if k != victim}
            fn["arguments"] = json.dumps(new_args)
            return _Corruption(out, "drop_required_arg")

        if strategy == "hallucinate_arg":
            candidates = [k for k in _HALLUCINATED_KEYS if k not in args and k not in props]
            if not candidates:
                candidates = [f"extra_param_{rng.randint(0, 999)}"]
            key = rng.choice(candidates)
            new_args = dict(args)
            new_args[key] = True
            fn["arguments"] = json.dumps(new_args)
            return _Corruption(out, "hallucinate_arg")

        if strategy == "swap_tool":
            pool = name_pool or [n for n in _GLOBAL_NAME_POOL if n != name]
            if not pool:
                continue
            fn["name"] = rng.choice(pool)
            return _Corruption(out, "swap_tool")

        if strategy == "corrupt_value":
            keys = [k for k in args if _corrupt_value(args[k], rng) is not None]
            if not keys:
                continue
            victim = rng.choice(keys)
            new_args = dict(args)
            new_args[victim] = _corrupt_value(args[victim], rng)
            fn["arguments"] = json.dumps(new_args)
            return _Corruption(out, "corrupt_value")

    return None


# ---------------------------------------------------------------------------
# Row -> preference triple
# ---------------------------------------------------------------------------

def _first_toolcall_index(messages: list[dict[str, Any]]) -> int:
    """Index of the first assistant turn carrying non-empty tool_calls, or -1."""
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            return i
    return -1


@dataclass
class BuildStats:
    rows_in: int = 0
    pairs_out: int = 0
    skipped_no_toolcall: int = 0
    skipped_no_corruption: int = 0
    skipped_render: int = 0
    skipped_identical: int = 0
    per_strategy: dict[str, int] = field(default_factory=dict)


def build_pair_from_row(
    row: dict[str, Any],
    tokenizer,
    rng: random.Random,
    stats: BuildStats,
) -> Optional[dict[str, str]]:
    """Turn one processed row into a rendered DPO triple, or None to skip.

    Renders through ``tokenizer`` so chosen/rejected exactly match the model's
    SFT output format. Returns dict with prompt/chosen/rejected/strategy.
    """
    messages = row.get("messages") or []
    tools = row.get("tools") or None

    i = _first_toolcall_index(messages)
    if i < 0:
        stats.skipped_no_toolcall += 1
        return None

    chosen_msg = messages[i]
    corruption = corrupt_tool_calls(chosen_msg["tool_calls"], tools or [], rng)
    if corruption is None:
        stats.skipped_no_corruption += 1
        return None

    rejected_msg = copy.deepcopy(chosen_msg)
    rejected_msg["tool_calls"] = corruption.tool_calls

    prompt_msgs = messages[:i]

    try:
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=True
        )
        full_chosen = tokenizer.apply_chat_template(
            prompt_msgs + [chosen_msg], tools=tools, tokenize=False,
            add_generation_prompt=False,
        )
        full_rejected = tokenizer.apply_chat_template(
            prompt_msgs + [rejected_msg], tools=tools, tokenize=False,
            add_generation_prompt=False,
        )
    except Exception as e:  # noqa: BLE001 — template can raise on odd rows
        log.debug("render failed: %s", e)
        stats.skipped_render += 1
        return None

    # The prompt must be a clean prefix so the completion is well-defined.
    if not (full_chosen.startswith(prompt_str) and full_rejected.startswith(prompt_str)):
        stats.skipped_render += 1
        return None

    chosen_str = full_chosen[len(prompt_str):]
    rejected_str = full_rejected[len(prompt_str):]

    if chosen_str == rejected_str or not chosen_str.strip():
        stats.skipped_identical += 1
        return None

    stats.per_strategy[corruption.strategy] = stats.per_strategy.get(corruption.strategy, 0) + 1
    stats.pairs_out += 1
    return {
        "prompt": prompt_str,
        "chosen": chosen_str,
        "rejected": rejected_str,
        "strategy": corruption.strategy,
    }


def build_preference_dataset(
    rows: list[dict[str, Any]],
    tokenizer,
    *,
    seed: int = 1234,
    val_fraction: float = 0.05,
    max_rows: Optional[int] = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], BuildStats]:
    """Build (train_pairs, val_pairs, stats) from processed rows.

    The val split uses the same ``seed`` as ``data.split_seed`` so it is stable
    across runs. ``max_rows`` caps the number of *input rows* scanned.
    """
    stats = BuildStats()
    rng = random.Random(seed)

    if max_rows is not None:
        rows = rows[:max_rows]

    pairs: list[dict[str, str]] = []
    for row in rows:
        stats.rows_in += 1
        pair = build_pair_from_row(row, tokenizer, rng, stats)
        if pair is not None:
            pairs.append(pair)

    # Stable shuffle + split.
    split_rng = random.Random(seed)
    split_rng.shuffle(pairs)
    n_val = int(len(pairs) * val_fraction)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    return train_pairs, val_pairs, stats


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
