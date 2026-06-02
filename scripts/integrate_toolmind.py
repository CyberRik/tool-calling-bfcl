"""
Integrate ToolMind graph_syn_datasets into the training pipeline.

Steps
-----
1. Stream ToolMind graph_syn_datasets (no open_datasets).
2. Convert conversations → messages (field rename only).
3. Validate each row through the existing schema.
4. Score every passing row on five quality signals.
5. Select 10,000 highest-scoring rows.
6. Write toolmind_10k.jsonl.
7. Blend with train.jsonl → train_with_toolmind_10k.jsonl.
8. Print statistics and 20 representative examples.

Run
---
    python scripts/integrate_toolmind.py
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# ── project imports ──────────────────────────────────────────────────────────
# Allow running from repo root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from toolcall_lm.data.schema import validate_example

# ── constants ─────────────────────────────────────────────────────────────────
HF_DATASET_ID   = "Nanbeige/ToolMind"
HF_SPLIT        = "graph_syn_datasets"
TARGET_N        = 10_000
STREAM_CAP      = 170_000          # stream at most this many rows (full split is 163k)
SEED            = 42
OUTPUT_DIR      = Path("data/train/processed")
OUTPUT_SUBSET   = OUTPUT_DIR / "toolmind_10k.jsonl"
OUTPUT_BLEND    = OUTPUT_DIR / "train_with_toolmind_10k.jsonl"
EXISTING_TRAIN  = OUTPUT_DIR / "train.jsonl"
LOG_EVERY       = 5_000            # print progress every N rows

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── scoring ───────────────────────────────────────────────────────────────────

def score_row(messages: list[dict]) -> dict[str, Any]:
    """
    Return a dict of quality signals and a composite score [0, 1].

    Signals
    -------
    dep_chain         True if ≥2 distinct tool-call turns (proxy for dependency chain)
    strong_dep_chain  True if a tool result is followed by another tool call
                      (strong evidence the model used the result)
    multi_turn        True if ≥2 user messages
    tool_result_used  True if any tool turn exists (model received a result)
    clarification     True if any assistant turn has content but no tool_calls
                      and is sandwiched between user messages (model asked back)
    has_think         True if any assistant content contains <think>
    n_user            Number of user turns
    n_tc_turns        Number of assistant turns that carry tool_calls
    n_tool_results    Number of tool turns
    n_total_turns     Total message count
    score             Composite [0, 1]
    """
    user_turns    = [m for m in messages if m.get("role") == "user"]
    asst_turns    = [m for m in messages if m.get("role") == "assistant"]
    tool_turns    = [m for m in messages if m.get("role") == "tool"]
    tc_turns      = [m for m in asst_turns if m.get("tool_calls")]

    n_user        = len(user_turns)
    n_tc_turns    = len(tc_turns)
    n_tool_results= len(tool_turns)
    n_total       = len(messages)

    multi_turn        = n_user >= 2
    dep_chain         = n_tc_turns >= 2
    tool_result_used  = n_tool_results >= 1
    has_think         = any("<think>" in str(m.get("content") or "") for m in asst_turns)

    # Strong dependency: a tool result is immediately (or soon) followed by another tc turn
    # Walk the message list: if we see role=tool then later role=assistant with tool_calls, count it.
    strong_dep = False
    saw_tool_result = False
    for m in messages:
        if m.get("role") == "tool":
            saw_tool_result = True
        elif m.get("role") == "assistant" and m.get("tool_calls") and saw_tool_result:
            strong_dep = True
            break

    # Clarification: assistant turn with content (not None/empty) but no tool_calls,
    # appearing between two user turns.
    clarification = False
    for i, m in enumerate(messages):
        if (m.get("role") == "assistant"
                and not m.get("tool_calls")
                and str(m.get("content") or "").strip()
                and i > 0 and i < len(messages) - 1):
            prev_user = any(messages[j].get("role") == "user" for j in range(max(0, i - 3), i))
            next_user = any(messages[j].get("role") == "user" for j in range(i + 1, min(len(messages), i + 4)))
            if prev_user and next_user:
                clarification = True
                break

    # Composite score — weighted sum, normalised to [0, 1].
    # Weights reflect importance for the target BFCL multi-turn gap.
    w = {
        "strong_dep_chain":  0.35,   # highest weight — strongest signal
        "dep_chain":         0.20,
        "multi_turn":        0.15,
        "tool_result_used":  0.10,
        "clarification":     0.10,
        "has_think":         0.05,
        "extra_turns":       0.05,   # bonus for longer conversations (capped)
    }
    extra_turns_score = min(1.0, (n_total - 2) / 20.0)  # saturates at 20 turns
    raw = (
        w["strong_dep_chain"] * float(strong_dep)
        + w["dep_chain"]      * float(dep_chain)
        + w["multi_turn"]     * float(multi_turn)
        + w["tool_result_used"] * float(tool_result_used)
        + w["clarification"]  * float(clarification)
        + w["has_think"]      * float(has_think)
        + w["extra_turns"]    * extra_turns_score
    )

    return {
        "dep_chain":        dep_chain,
        "strong_dep_chain": strong_dep,
        "multi_turn":       multi_turn,
        "tool_result_used": tool_result_used,
        "clarification":    clarification,
        "has_think":        has_think,
        "n_user":           n_user,
        "n_tc_turns":       n_tc_turns,
        "n_tool_results":   n_tool_results,
        "n_total_turns":    n_total,
        "score":            raw,
    }


# ── conversion ────────────────────────────────────────────────────────────────

def convert_row(raw: dict) -> dict | None:
    """
    Convert a ToolMind graph_syn row to the unified training schema.

    ToolMind stores:
        {"conversations": [{role, content, tool_calls?}, ...], "tools": [...]}
    Target schema:
        {"tools": [...], "messages": [{role, content, tool_calls?, tool_call_id?}, ...]}

    Two issues in ToolMind data that need fixing:
    1. tool_calls[].function.arguments is a dict, not a JSON string.
    2. tool messages have no tool_call_id — synthesised from the preceding
       assistant turn's tool_call ids (popped in order for parallel calls).

    Returns None if the row fails schema validation after conversion.
    """
    conversations = raw.get("messages") or raw.get("conversations") or []
    tools         = raw.get("tools") or []

    clean_messages: list[dict] = []
    pending_tc_ids: list[str] = []   # IDs from the last assistant tool-call turn

    for idx, turn in enumerate(conversations):
        role = turn.get("role", "")
        msg: dict[str, Any] = {"role": role}

        content = turn.get("content")
        if content is not None:
            msg["content"] = str(content)

        if role == "assistant":
            tcs = turn.get("tool_calls")
            if tcs:
                normalised_tcs = []
                for i, tc in enumerate(tcs):
                    fn   = (tc.get("function") or {})
                    args = fn.get("arguments", "{}")
                    if isinstance(args, dict):
                        args = json.dumps(args, ensure_ascii=False)
                    elif not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    # Synthesise a stable id if none present
                    tc_id = tc.get("id") or f"call_{idx}_{i}"
                    normalised_tcs.append({
                        "id":   tc_id,
                        "type": "function",
                        "function": {
                            "name":      fn.get("name", ""),
                            "arguments": args,
                        },
                    })
                msg["tool_calls"] = normalised_tcs
                # Reset pending ids for the next batch of tool-result turns
                pending_tc_ids = [tc["id"] for tc in normalised_tcs]
            else:
                pending_tc_ids = []   # NL turn resets the pending list

        elif role == "tool":
            # Synthesise tool_call_id from the preceding assistant turn's calls.
            tcid = turn.get("tool_call_id")
            if not tcid:
                if pending_tc_ids:
                    tcid = pending_tc_ids.pop(0)   # consume in order
                else:
                    tcid = f"call_auto_{idx}"      # fallback (rare)
            msg["tool_call_id"] = tcid

        # Carry through any explicit tool_call_id on non-tool roles (rare)
        elif turn.get("tool_call_id"):
            msg["tool_call_id"] = turn["tool_call_id"]

        name = turn.get("name")
        if name:
            msg["name"] = name

        clean_messages.append(msg)

    row = {"tools": tools, "messages": clean_messages, "source_dataset": "toolmind"}

    try:
        validate_example(row)
        return row
    except (ValueError, Exception):
        return None


# ── streaming & scoring ───────────────────────────────────────────────────────

def stream_and_score() -> list[dict]:
    """Stream the ToolMind graph_syn_datasets split, convert, validate, score.

    Returns a list of dicts with keys: row, signals.
    """
    import json
    from collections import defaultdict
    import time
    
    log.info("Reading local file data/toolmind/raw/toolmind_10k.jsonl ...")

    scored: list[dict] = []
    counters = defaultdict(int)
    t0 = time.monotonic()

    with open("data/toolmind/raw/toolmind_10k.jsonl", "r") as f:
        for line in f:
            raw = json.loads(line)
            counters["streamed"] += 1
            if counters["streamed"] > STREAM_CAP:
                break

            if counters["streamed"] % LOG_EVERY == 0:
                elapsed = time.monotonic() - t0
                log.info(
                    "Streamed %6d | passed %5d | rejected %5d | elapsed %.0fs",
                    counters["streamed"],
                    counters["passed"],
                    counters["rejected"],
                    elapsed,
                )

            row = convert_row(raw)
            if row is None:
                counters["rejected"] += 1
                continue

            signals = score_row(row["messages"])
            counters["passed"] += 1

            # Hard filter: skip trivially single-turn with ≤1 tool call.
            if not signals["multi_turn"] and signals["n_tc_turns"] <= 1:
                counters["filtered_trivial"] += 1
                continue

            counters["candidate"] += 1
            scored.append({"row": row, "signals": signals})

    elapsed = time.monotonic() - t0
    log.info("─" * 60)
    log.info("Stream complete in %.1f s", elapsed)
    log.info("  Streamed total  : %d", counters["streamed"])
    log.info("  Schema passed   : %d", counters["passed"])
    log.info("  Schema rejected : %d", counters["rejected"])
    log.info("  Hard-filtered   : %d  (single-turn ≤1 tool call)", counters["filtered_trivial"])
    log.info("  Candidates      : %d", counters["candidate"])
    return scored


# ── selection ─────────────────────────────────────────────────────────────────

def select_top_n(scored: list[dict], n: int, seed: int) -> list[dict]:
    """
    Select n rows from the scored pool.

    Strategy
    --------
    Sort by composite score descending; break ties with n_total_turns (longer
    conversations preferred). Add a small jitter so identical-scoring rows have
    diversity. Finally shuffle the selected set so the output file isn't sorted.
    """
    rng = random.Random(seed)

    for item in scored:
        # Jitter: ±0.02 so ties don't always pick the first-seen rows.
        item["sort_key"] = item["signals"]["score"] + rng.uniform(-0.02, 0.02)

    scored.sort(key=lambda x: (x["sort_key"], x["signals"]["n_total_turns"]), reverse=True)
    selected = scored[:n]
    rng.shuffle(selected)
    return selected


# ── statistics ────────────────────────────────────────────────────────────────

def compute_stats(items: list[dict]) -> dict:
    n = len(items)
    if n == 0:
        return {}

    def mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    sigs = [i["signals"] for i in items]
    return {
        "n":                    n,
        "multi_turn_rate":      mean([float(s["multi_turn"]) for s in sigs]),
        "dep_chain_rate":       mean([float(s["dep_chain"]) for s in sigs]),
        "strong_dep_chain_rate":mean([float(s["strong_dep_chain"]) for s in sigs]),
        "tool_result_used_rate":mean([float(s["tool_result_used"]) for s in sigs]),
        "clarification_rate":   mean([float(s["clarification"]) for s in sigs]),
        "has_think_rate":       mean([float(s["has_think"]) for s in sigs]),
        "avg_total_turns":      mean([s["n_total_turns"] for s in sigs]),
        "avg_user_turns":       mean([s["n_user"] for s in sigs]),
        "avg_tc_turns":         mean([s["n_tc_turns"] for s in sigs]),
        "avg_tool_results":     mean([s["n_tool_results"] for s in sigs]),
        "avg_score":            mean([s["score"] for s in sigs]),
        "score_distribution": {
            "≥0.80": sum(1 for s in sigs if s["score"] >= 0.80),
            "0.60–0.79": sum(1 for s in sigs if 0.60 <= s["score"] < 0.80),
            "0.40–0.59": sum(1 for s in sigs if 0.40 <= s["score"] < 0.60),
            "<0.40":  sum(1 for s in sigs if s["score"] < 0.40),
        },
    }


def print_stats(label: str, stats: dict) -> None:
    log.info("─" * 60)
    log.info("STATISTICS: %s", label)
    log.info("  Rows                    : %d", stats["n"])
    log.info("  Multi-turn rate         : %.1f%%", stats["multi_turn_rate"] * 100)
    log.info("  Dep-chain rate          : %.1f%%", stats["dep_chain_rate"] * 100)
    log.info("  Strong dep-chain rate   : %.1f%%", stats["strong_dep_chain_rate"] * 100)
    log.info("  Tool-result-used rate   : %.1f%%", stats["tool_result_used_rate"] * 100)
    log.info("  Clarification rate      : %.1f%%", stats["clarification_rate"] * 100)
    log.info("  Has-think rate          : %.1f%%", stats["has_think_rate"] * 100)
    log.info("  Avg total turns         : %.2f", stats["avg_total_turns"])
    log.info("  Avg user turns          : %.2f", stats["avg_user_turns"])
    log.info("  Avg TC turns            : %.2f", stats["avg_tc_turns"])
    log.info("  Avg tool results        : %.2f", stats["avg_tool_results"])
    log.info("  Avg composite score     : %.3f", stats["avg_score"])
    log.info("  Score distribution:")
    for band, cnt in stats["score_distribution"].items():
        log.info("    %-12s %5d  (%.1f%%)", band, cnt, cnt / stats["n"] * 100)


# ── I/O ───────────────────────────────────────────────────────────────────────

def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path.stat().st_size


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ── pretty-print examples ─────────────────────────────────────────────────────

def print_examples(items: list[dict], n: int = 20) -> None:
    log.info("─" * 60)
    log.info("20 REPRESENTATIVE EXAMPLES (sorted by score desc)")
    log.info("─" * 60)

    # Sort by score for display
    display = sorted(items, key=lambda x: x["signals"]["score"], reverse=True)[:n]

    for idx, item in enumerate(display, 1):
        sig = item["signals"]
        msgs = item["row"]["messages"]
        tools = item["row"]["tools"]
        tool_names = [t.get("function", {}).get("name", "?") for t in tools]

        print(f"\n{'─'*60}")
        print(f"  Example {idx:02d} | score={sig['score']:.3f} | "
              f"turns={sig['n_total_turns']} | users={sig['n_user']} | "
              f"tc={sig['n_tc_turns']} | results={sig['n_tool_results']}")
        flags = []
        if sig["strong_dep_chain"]: flags.append("STRONG_DEP")
        elif sig["dep_chain"]:      flags.append("DEP_CHAIN")
        if sig["multi_turn"]:       flags.append("MULTI_TURN")
        if sig["clarification"]:    flags.append("CLARIFY")
        if sig["has_think"]:        flags.append("THINK")
        print(f"  Flags : {' | '.join(flags) or '-'}")
        print(f"  Tools ({len(tools)}): {tool_names[:4]}")

        for m in msgs:
            role    = m.get("role", "?")
            content = str(m.get("content") or "")
            tcs     = m.get("tool_calls") or []

            if role == "system":
                print(f"  [system]: {content[:80]}")
            elif role == "user":
                print(f"  [user] : {content[:100]}")
            elif role == "assistant":
                if tcs:
                    tc_info = []
                    for tc in tcs:
                        fn   = tc.get("function", {})
                        name = fn.get("name", "?")
                        args = fn.get("arguments", "{}")
                        if isinstance(args, str):
                            try:
                                args_obj = json.loads(args)
                                args_str = ", ".join(f"{k}={v!r}" for k, v in list(args_obj.items())[:3])
                            except Exception:
                                args_str = args[:60]
                        else:
                            args_str = str(args)[:60]
                        tc_info.append(f"{name}({args_str})")
                    print(f"  [asst]  TOOL_CALL: {' | '.join(tc_info)}")
                else:
                    # strip <think> for display
                    think_end = content.find("</think>")
                    if think_end >= 0:
                        think_snip = content[content.find("<think>")+7:think_end][:50]
                        after      = content[think_end+8:].strip()[:80]
                        print(f"  [asst]  <think>{think_snip!r}...</think>")
                        if after:
                            print(f"  [asst]  {after!r}")
                    else:
                        print(f"  [asst]  {content[:100]!r}")
            elif role == "tool":
                # Try to parse tool result for readability
                try:
                    result_obj = json.loads(content)
                    result_str = json.dumps(result_obj, ensure_ascii=False)[:120]
                except Exception:
                    result_str = content[:120]
                print(f"  [tool]  result: {result_str}")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    rng = random.Random(SEED)

    # ── 1. Stream, convert, validate, score ──────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 1: Stream ToolMind graph_syn_datasets")
    log.info("=" * 60)
    scored = stream_and_score()

    if len(scored) < TARGET_N:
        log.warning("Only %d candidates; target was %d. Will use all.", len(scored), TARGET_N)

    # ── 2. Statistics on full candidate pool ─────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 2: Candidate pool statistics")
    log.info("=" * 60)
    pool_stats = compute_stats(scored)
    print_stats("Full candidate pool", pool_stats)

    # ── 3. Select top 10,000 ─────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 3: Select top %d by composite score", TARGET_N)
    log.info("=" * 60)
    selected = select_top_n(scored, TARGET_N, SEED)
    log.info("Selected %d rows.", len(selected))

    # ── 4. Statistics on selected subset ─────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 4: Selected subset statistics")
    log.info("=" * 60)
    sel_stats = compute_stats(selected)
    print_stats("Selected 10k subset", sel_stats)

    # ── 5. Write toolmind_10k.jsonl ───────────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 5: Write toolmind_10k.jsonl")
    log.info("=" * 60)
    subset_rows = [item["row"] for item in selected]
    size_subset = write_jsonl(OUTPUT_SUBSET, subset_rows)
    log.info("  Wrote %d rows → %s  (%.1f MB)", len(subset_rows), OUTPUT_SUBSET, size_subset / 1024 / 1024)

    # ── 6. Blend with existing train.jsonl ────────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 6: Blend with existing train.jsonl")
    log.info("=" * 60)
    if not EXISTING_TRAIN.exists():
        log.warning("Existing train.jsonl not found at %s. Blend will be toolmind_10k only.", EXISTING_TRAIN)
        existing_rows: list[dict] = []
    else:
        log.info("Loading %s ...", EXISTING_TRAIN)
        existing_rows = load_jsonl(EXISTING_TRAIN)
        log.info("  Loaded %d existing rows.", len(existing_rows))

    blended = existing_rows + subset_rows
    rng.shuffle(blended)
    size_blend = write_jsonl(OUTPUT_BLEND, blended)
    log.info("  Blended total : %d rows  (existing %d + toolmind %d)",
             len(blended), len(existing_rows), len(subset_rows))
    log.info("  Wrote → %s  (%.1f MB)", OUTPUT_BLEND, size_blend / 1024 / 1024)

    # ── 7. Multi-turn composition of blended file ─────────────────────────────
    log.info("=" * 60)
    log.info("STEP 7: Blended file composition")
    log.info("=" * 60)
    multi_turn_blend = 0
    for row in blended:
        msgs = row.get("messages", [])
        if sum(1 for m in msgs if m.get("role") == "user") > 1:
            multi_turn_blend += 1
    log.info("  Blended rows              : %d", len(blended))
    log.info("  Multi-turn in blend       : %d  (%.1f%%)",
             multi_turn_blend, multi_turn_blend / len(blended) * 100 if blended else 0)
    log.info("  Multi-turn from toolmind  : %d  (%.1f%% of toolmind subset)",
             sum(1 for i in selected if i["signals"]["multi_turn"]),
             sel_stats["multi_turn_rate"] * 100)

    # ── 8. Print 20 representative examples ───────────────────────────────────
    log.info("=" * 60)
    log.info("STEP 8: 20 representative examples")
    log.info("=" * 60)
    print_examples(selected, n=20)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("DONE")
    log.info("=" * 60)
    log.info("  toolmind_10k.jsonl            : %s  (%.1f MB, %d rows)",
             OUTPUT_SUBSET, size_subset / 1024 / 1024, len(subset_rows))
    log.info("  train_with_toolmind_10k.jsonl : %s  (%.1f MB, %d rows)",
             OUTPUT_BLEND, size_blend / 1024 / 1024, len(blended))


if __name__ == "__main__":
    main()
