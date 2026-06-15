"""Generate executor-grounded multi-turn ERROR-RECOVERY trajectories (Stage A2).

Why this exists
---------------
The EXP5 audit (docs/EXP5_MULTITURN_AUDIT.md) showed the model never learned to
*recover* from a tool error: it ignores `{"error": ...}`, re-emits the whole call
list, and loops. The fix is SFT data that demonstrates the recovery arc against a
STATEFUL tool surface like the BFCL multi-turn classes.

How it stays faithful (the key design choice)
---------------------------------------------
Unlike the teacher-generated modes in `generate_synthetic_multiturn.py`, this
script does NOT let an LLM invent tool results. It imports the REAL BFCL backend
(`GorillaFileSystem`), seeds a NOVEL scenario (our own file trees + tasks — NOT
the BFCL test cases), and EXECUTES each call to capture authentic
`{"error": ...}` / success results. Every emitted arc is therefore guaranteed:
  * the first attempt genuinely errors,
  * the corrective sequence genuinely succeeds (verified by re-execution),
  * no already-succeeded call is re-issued.

This teaches: read the raw error, issue ONLY the next corrective action
(inspect with ls/find, navigate with cd, create with touch, ...), then stop with
the literal `[]` once the goal state is reached.

Output format matches the blend's raw schema exactly:
  {"messages": [...openai-chat...], "tools": [...openai tool specs...]}
so `scripts/build_synthetic_blend.py` consumes it like the other raw files.

CPU-only — no teacher / GPU needed (safe to run while training holds the GPU).

Usage (from repo root):
    python synthetic_data_gen/generate_recovery_multistep.py \\
        --num-examples 200 --seed 42 \\
        --output data/train/raw/synthetic_recovery_multistep.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Real BFCL backend (installed in the venv as bfcl_eval).
from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.gorilla_file_system import (
    GorillaFileSystem,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FUNC_DOC = (
    REPO_ROOT
    / "data/bfcl/berkeley-function-call-leaderboard/data/multi_turn_func_doc/gorilla_file_system.json"
)

# ---------------------------------------------------------------------------
# Word banks for novel (non-BFCL) scenarios
# ---------------------------------------------------------------------------
ROOT_NAMES = ["workspace", "home", "project", "data", "sandbox"]
DIR_NAMES = ["reports", "documents", "archive", "drafts", "notes", "configs",
             "backups", "media", "research", "invoices"]
FILE_STEMS = ["summary", "budget", "readme", "config", "draft", "minutes",
              "proposal", "ledger", "manifest", "changelog", "todo", "schema"]
FILE_EXTS = [".txt", ".md", ".csv", ".log", ".json"]
SENTENCES = [
    "Quarterly numbers look strong across all regions.",
    "Remember to back up the database before the migration.",
    "The meeting is rescheduled to Thursday at 10am.",
    "Initial draft — needs a second review pass.",
    "All unit tests passed on the latest build.",
    "Vendor invoice is due at the end of the month.",
]


def _rng_file(rng: random.Random) -> str:
    return rng.choice(FILE_STEMS) + rng.choice(FILE_EXTS)


# ---------------------------------------------------------------------------
# Tool specs (wrap BFCL func-doc entries into OpenAI tool format)
# ---------------------------------------------------------------------------
def _load_tools() -> list[dict]:
    # func-doc ships as JSONL (one function spec per line).
    raw = [json.loads(line) for line in FUNC_DOC.read_text().splitlines() if line.strip()]
    tools = []
    for fn in raw:
        tools.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "dict", "properties": {}}),
            },
        })
    return tools


# ---------------------------------------------------------------------------
# Scenario builders. Each returns (scenario_dict, user_text, steps) where
# `steps` is a list of (func_name, args_dict). steps[0] is the wrong attempt;
# the final step must succeed. The driver EXECUTES + verifies before emitting.
# ---------------------------------------------------------------------------
def _scn_cat_in_subdir(rng):
    root = rng.choice(ROOT_NAMES)
    sub = rng.choice(DIR_NAMES)
    fname = _rng_file(rng)
    content = rng.choice(SENTENCES)
    distractor = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            fname: {"type": "file", "content": content}}},
        distractor: {"type": "file", "content": rng.choice(SENTENCES)},
    }}}}
    user = f"Show me the contents of {fname}."
    steps = [
        ("cat", {"file_name": fname}),       # error: file is in sub/
        ("ls", {}),                          # inspect
        ("cd", {"folder": sub}),             # navigate
        ("cat", {"file_name": fname}),       # success
    ]
    return scenario, user, steps


def _scn_echo_needs_touch(rng):
    root = rng.choice(ROOT_NAMES)
    fname = _rng_file(rng)
    content = rng.choice(SENTENCES)
    scenario = {"root": {root: {"type": "directory", "contents": {
        _rng_file(rng): {"type": "file", "content": rng.choice(SENTENCES)},
    }}}}
    user = f"Save the note '{content}' into a file called {fname}."
    steps = [
        ("echo", {"content": content, "file_name": fname}),  # error: no such file
        ("touch", {"file_name": fname}),                     # create
        ("echo", {"content": content, "file_name": fname}),  # success
    ]
    return scenario, user, steps


def _scn_rm_in_subdir(rng):
    root = rng.choice(ROOT_NAMES)
    sub = rng.choice(DIR_NAMES)
    fname = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            fname: {"type": "file", "content": rng.choice(SENTENCES)}}},
    }}}}
    user = f"Delete the file {fname}."
    steps = [
        ("rm", {"file_name": fname}),        # error: not in cwd
        ("find", {"name": fname}),           # locate
        ("cd", {"folder": sub}),             # navigate
        ("rm", {"file_name": fname}),        # success
    ]
    return scenario, user, steps


def _scn_rmdir_not_empty(rng):
    root = rng.choice(ROOT_NAMES)
    target = rng.choice(DIR_NAMES)
    fname = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        target: {"type": "directory", "contents": {
            fname: {"type": "file", "content": rng.choice(SENTENCES)}}},
    }}}}
    user = f"Remove the {target} directory."
    steps = [
        ("rmdir", {"dir_name": target}),     # error: not empty
        ("cd", {"folder": target}),          # enter
        ("rm", {"file_name": fname}),        # empty it
        ("cd", {"folder": ".."}),            # back up
        ("rmdir", {"dir_name": target}),     # success
    ]
    return scenario, user, steps


def _scn_mv_rename_in_subdir(rng):
    root = rng.choice(ROOT_NAMES)
    sub = rng.choice(DIR_NAMES)
    src = _rng_file(rng)
    dst = _rng_file(rng)
    while dst == src:
        dst = _rng_file(rng)
    scenario = {"root": {root: {"type": "directory", "contents": {
        sub: {"type": "directory", "contents": {
            src: {"type": "file", "content": rng.choice(SENTENCES)}}},
    }}}}
    user = f"Rename {src} to {dst}."
    steps = [
        ("mv", {"source": src, "destination": dst}),   # error: src not in cwd
        ("cd", {"folder": sub}),                        # navigate
        ("mv", {"source": src, "destination": dst}),    # success
    ]
    return scenario, user, steps


SCENARIOS = [
    _scn_cat_in_subdir,
    _scn_echo_needs_touch,
    _scn_rm_in_subdir,
    _scn_rmdir_not_empty,
    _scn_mv_rename_in_subdir,
]


# ---------------------------------------------------------------------------
# Execution + assembly
# ---------------------------------------------------------------------------
def _render(result) -> str:
    """Stringify a backend return the way BFCL surfaces it to the model."""
    if result is None:
        return "None"
    return json.dumps(result, ensure_ascii=False)


def _is_error(result) -> bool:
    return isinstance(result, dict) and "error" in result


def _build_example(scenario, user, steps, tools) -> dict | None:
    """Execute steps against a fresh backend; return a chat example or None if
    the arc does not have the required error->recover->success shape."""
    fs = GorillaFileSystem()
    fs._load_scenario(scenario)

    results = []
    for fname, args in steps:
        method = getattr(fs, fname, None)
        if method is None:
            return None
        try:
            results.append(method(**args))
        except Exception:
            return None

    # Shape checks: first attempt errors, final attempt succeeds, and no
    # successful call signature is ever repeated (anti-re-emit guarantee).
    if not _is_error(results[0]):
        return None
    if _is_error(results[-1]):
        return None
    seen_ok: set[str] = set()
    for (fname, args), res in zip(steps, results):
        if not _is_error(res):
            sig = json.dumps([fname, args], sort_keys=True)
            if sig in seen_ok:
                return None  # would re-issue a succeeded call
            seen_ok.add(sig)

    # Assemble OpenAI-chat messages: each call is its own assistant turn followed
    # by its tool result. Final assistant turn is the literal "[]".
    messages = [{"role": "user", "content": user}]
    for i, ((fname, args), res) in enumerate(zip(steps, results)):
        cid = f"call_{i}"
        messages.append({"role": "assistant", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": fname, "arguments": args}}]})
        messages.append({"role": "tool", "content": _render(res), "tool_call_id": cid})
    messages.append({"role": "assistant", "content": "[]"})

    return {"messages": messages, "tools": tools}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-examples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path,
                    default=REPO_ROOT / "data/train/raw/synthetic_recovery_multistep.jsonl")
    ap.add_argument("--append", action="store_true",
                    help="Append instead of overwrite (default overwrites).")
    args = ap.parse_args()

    if not FUNC_DOC.exists():
        print(f"ERROR: BFCL func doc not found: {FUNC_DOC}", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    tools = _load_tools()

    accepted, skipped = [], 0
    # Round-robin the families for balanced coverage.
    attempts = 0
    while len(accepted) < args.num_examples and attempts < args.num_examples * 20:
        attempts += 1
        builder = SCENARIOS[len(accepted) % len(SCENARIOS)] if rng.random() < 0.5 \
            else rng.choice(SCENARIOS)
        scenario, user, steps = builder(rng)
        ex = _build_example(scenario, user, steps, tools)
        if ex is None:
            skipped += 1
            continue
        accepted.append(ex)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with open(args.output, mode, encoding="utf-8") as fh:
        for ex in accepted:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Done: {len(accepted)} written, {skipped} skipped (failed shape check).")
    print(f"Output: {args.output} (mode={'append' if args.append else 'overwrite'})")


if __name__ == "__main__":
    main()
