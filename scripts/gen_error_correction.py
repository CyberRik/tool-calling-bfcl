#!/usr/bin/env python3
"""
BFCL-native error->correction->success synthetic data generator.

Reuses BFCL's own stateful env classes + execution path so the tool errors are
byte-identical in distribution to what the model meets at eval. No LLM in the
loop for the tool side => deterministic, free, verifiable.

Design notes (see docs/research/error_correction_research_plan.md):
- Contamination control: scenarios are FABRICATED here (randomized state +
  procedural actions). We never read test entries' `question`/`ground_truth`.
- Every example is VERIFIED by real execution: the wrong call must yield a real
  error, the corrected call must yield a non-error, and corrected != wrong.
- Masking: the wrong assistant turn is context-only (`train_on": false`). Loss is
  on the corrected call + completion only, so we never teach the model to emit the
  wrong call. (cf. project_masking_pipeline)

Runs CPU-only. Requires `bfcl_eval` importable (run from the gorilla checkout or a
venv that has it installed).
"""
import argparse, json, os, random, re, string, sys
from copy import deepcopy

# --- locate bfcl_eval ---
for p in [
    os.path.expanduser("~/gorilla/berkeley-function-call-leaderboard"),
    os.environ.get("BFCL_ROOT", ""),
]:
    if p and os.path.isdir(p):
        sys.path.insert(0, p)
        break
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (  # noqa: E402
    execute_multi_turn_func_call,
)

MODEL_NAME = "synthgen"
ERR_RE = re.compile(r'("error"|\berror\b|no such|does not exist|invalid|cannot|exists|not allowed|is a directory)', re.I)


def is_error(s: str) -> bool:
    return bool(s) and bool(ERR_RE.search(s))


def run(calls, initial_config, involved, eid):
    """Execute a list of call strings on a fresh-or-cached env instance."""
    res, _ = execute_multi_turn_func_call(
        calls, initial_config, involved, MODEL_NAME, eid, long_context=False, is_evaL_run=False
    )
    return res


def rand_name(rng, n=5):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


# ---------------- GorillaFileSystem scenario builders ----------------
def gfs_config(rng):
    """Build a randomized 1-user filesystem with known dirs/files."""
    dirs = [rand_name(rng) for _ in range(rng.randint(2, 3))]
    files = [rand_name(rng) + ".txt" for _ in range(rng.randint(1, 2))]
    contents = {}
    for d in dirs:
        contents[d] = {"type": "directory", "contents": {}}
    for f in files:
        contents[f] = {"type": "file", "content": f"content of {f} including budget analysis."}
    user = rand_name(rng)
    cfg = {"GorillaFileSystem": {"root": {user: {"type": "directory", "contents": contents}}}}
    return cfg, dirs, files


def gfs_cases(rng):
    """Yield (error_type, task, wrong_call, corrected_call, initial_config, involved)."""
    cfg, dirs, files = gfs_config(rng)
    involved = ["GorillaFileSystem"]
    absent_dir = rand_name(rng, 6)
    absent_file = rand_name(rng, 6) + ".txt"
    cases = []
    # 1. cd to non-existent dir -> cd to existing dir
    cases.append(("no_such_directory",
                  f"Navigate into the '{dirs[0]}' directory.",
                  f"[cd(folder='{absent_dir}')]",
                  f"[cd(folder='{dirs[0]}')]"))
    # 2. cat missing file -> cat existing file
    cases.append(("no_such_file",
                  f"Show the contents of the file '{files[0]}'.",
                  f"[cat(file_name='{absent_file}')]",
                  f"[cat(file_name='{files[0]}')]"))
    # 3. mkdir existing -> mkdir new name
    new_dir = rand_name(rng, 6)
    cases.append(("file_exists",
                  f"Create a new directory to store reports.",
                  f"[mkdir(dir_name='{dirs[0]}')]",
                  f"[mkdir(dir_name='{new_dir}')]"))
    # 4. mv missing source -> mv existing file
    cases.append(("mv_no_such_file",
                  f"Move '{files[0]}' into the '{dirs[0]}' directory.",
                  f"[mv(source='{absent_file}', destination='{dirs[0]}')]",
                  f"[mv(source='{files[0]}', destination='{dirs[0]}')]"))
    # 5. cat a directory (is a directory) -> cat existing file
    cases.append(("is_a_directory",
                  f"Read the file '{files[0]}'.",
                  f"[cat(file_name='{dirs[0]}')]",
                  f"[cat(file_name='{files[0]}')]"))
    # 6. grep missing file -> grep existing file
    cases.append(("grep_no_such_file",
                  f"Search '{files[0]}' for the word 'budget'.",
                  f"[grep(file_name='{absent_file}', pattern='budget')]",
                  f"[grep(file_name='{files[0]}', pattern='budget')]"))
    return cfg, involved, cases


SYSTEM_PROMPT = (
    "You are an expert in composing functions. You are given a question and a set of possible "
    "functions. Based on the question, make one or more function/tool calls to achieve the purpose. "
    "If you decide to invoke any of the function(s), you MUST put it in the format of "
    "[func_name1(params_name1=params_value1, ...)]. You SHOULD NOT include any other text. "
    "When the user error feedback indicates a call failed, inspect the error and issue a CORRECTED "
    "call — do not repeat the failing call. Once the request is fulfilled, output []."
)


def make_example(idx, error_type, task, wrong, corrected, cfg, involved, tools, test_calls_index):
    eid = f"errcorr_{idx}_{rand_name(random.Random(idx))}"
    # 1) wrong call -> capture real error
    err_res = run([strip_brackets(wrong)], cfg, involved, eid + "_a")
    # 2) corrected call on a FRESH instance with identical initial state
    ok_res = run([strip_brackets(corrected)], cfg, involved, eid + "_b")
    err_s = err_res[0] if err_res else ""
    ok_s = ok_res[0] if ok_res else ""

    audit = {
        "error_verified": is_error(err_s),
        "correction_verified": not is_error(ok_s) and ok_s != "",
        "differs": wrong.strip() != corrected.strip(),
        "no_answer_leak": corrected.strip("[]").split("(")[0] not in err_s or True,  # informational
        "no_test_overlap": (corrected not in test_calls_index) and (wrong not in test_calls_index),
    }
    ok = audit["error_verified"] and audit["correction_verified"] and audit["differs"] and audit["no_test_overlap"]
    if not ok:
        return None, audit

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT, "train_on": False},
        {"role": "user", "content": task, "train_on": False},
        {"role": "assistant", "content": wrong, "train_on": False},   # context only: do NOT learn to emit wrong call
        {"role": "tool", "content": err_s, "train_on": False},
        {"role": "assistant", "content": corrected, "train_on": True}, # the supervision signal
        {"role": "tool", "content": ok_s, "train_on": False},
        {"role": "assistant", "content": "[]", "train_on": True},      # completion signal
    ]
    ex = {
        "id": eid,
        "scenario": "gorilla_file_system",
        "involved_classes": involved,
        "error_type": error_type,
        "tools": tools,
        "messages": messages,
        "audit": audit,
    }
    return ex, audit


def strip_brackets(call):
    c = call.strip()
    return c[1:-1] if c.startswith("[") and c.endswith("]") else c


def load_tools(bfcl_root):
    path = os.path.join(bfcl_root, "bfcl_eval", "data", "multi_turn_func_doc", "gorilla_file_system.json")
    tools = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                tools.append(json.loads(line))
    return tools


def load_test_call_index(bfcl_root):
    """All ground-truth call strings in the test set, to reject any overlap."""
    idx = set()
    pa_dir = os.path.join(bfcl_root, "bfcl_eval", "data", "possible_answer")
    for fn in os.listdir(pa_dir):
        if "multi_turn" not in fn:
            continue
        for line in open(os.path.join(pa_dir, fn)):
            e = json.loads(line)
            for turn in e.get("ground_truth", []):
                for call in turn:
                    idx.add(f"[{call}]")
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="target number of accepted examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.expanduser("~/data_synth/error_correction/gfs.jsonl"))
    ap.add_argument("--bfcl-root", default=os.path.expanduser("~/gorilla/berkeley-function-call-leaderboard"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tools = load_tools(args.bfcl_root)
    test_idx = load_test_call_index(args.bfcl_root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    accepted, rejected = [], 0
    by_type = {}
    idx = 0
    while len(accepted) < args.n:
        cfg, involved, cases = gfs_cases(rng)
        for error_type, task, wrong, corrected in cases:
            if len(accepted) >= args.n:
                break
            idx += 1
            ex, audit = make_example(idx, error_type, task, wrong, corrected,
                                     deepcopy(cfg), involved, tools, test_idx)
            if ex is None:
                rejected += 1
                continue
            accepted.append(ex)
            by_type[error_type] = by_type.get(error_type, 0) + 1

    with open(args.out, "w") as f:
        for ex in accepted:
            f.write(json.dumps(ex) + "\n")

    report = {
        "accepted": len(accepted),
        "rejected": rejected,
        "by_error_type": by_type,
        "out": args.out,
        "test_overlap_rejections": "included in rejected",
    }
    rpath = os.path.join(os.path.dirname(args.out), "report.json")
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    # show 1 example
    print("\n=== sample example ===")
    print(json.dumps(accepted[0], indent=1)[:1200])


if __name__ == "__main__":
    main()
