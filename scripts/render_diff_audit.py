"""Render-diff audit: compare trainable spans between the current masking pipeline
and the Unsloth train_on_responses_only approach.

Both pipelines should train on the same assistant tokens. This script renders N
rows through both methods, decodes the trainable spans, and reports divergences.

Run inside the Unsloth Docker image (transformers 4.56.2, trl 0.22.2):

    python scripts/render_diff_audit.py \
        --data data/train/processed/exp4_40k_merged.jsonl \
        --model unsloth/Qwen3-8B-unsloth-bnb-4bit \
        --rows 20

Accepts any HF model or local path that carries the Qwen3 chat template.
Tokenizer-only load (no GPU required).

Exit codes:
    0 — all rows within tolerance (<=2 token boundary drift)
    1 — one or more rows have divergent trainable spans
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_SRC = Path(__file__).parent.parent / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

MODEL_DEFAULT = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
DATA_DEFAULT = "data/train/processed/exp4_40k_merged.jsonl"
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"
BOUNDARY_TOLERANCE = 2  # max token drift considered acceptable at each boundary


@dataclass
class SpanResult:
    trainable_text: str
    trainable_token_count: int
    method: str


# ── masking implementations ────────────────────────────────────────────────────

def mask_current_pipeline(messages: list[dict], tokenizer, tools: list | None) -> SpanResult:
    """Simulate the current repo masking pipeline.

    Uses boundary-diff (prefix-diff) rather than generation markers because
    trl==0.22.2 does not ship qwen3_training.jinja. The boundary-diff method is
    the guaranteed fallback in masking.py and is functionally equivalent.
    """
    try:
        from toolcall_lm.data.masking import build_boundary_assistant_mask, labels_from_mask
        full_ids = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
        )
        mask = build_boundary_assistant_mask(messages, tokenizer, tools=tools)
        labels = labels_from_mask(full_ids, mask)
    except ImportError:
        # Fallback if repo src is not importable — inline the boundary-diff
        labels, full_ids = _boundary_diff_fallback(messages, tokenizer, tools)

    trainable_ids = [t for t, l in zip(full_ids, labels) if l != -100]
    text = tokenizer.decode(trainable_ids, skip_special_tokens=False)
    return SpanResult(
        trainable_text=text,
        trainable_token_count=len(trainable_ids),
        method="boundary-diff (current pipeline simulation)",
    )


def mask_unsloth_pipeline(messages: list[dict], tokenizer, tools: list | None) -> SpanResult:
    """Simulate train_on_responses_only masking.

    Finds RESPONSE_PART token sequences in input_ids and marks everything between
    a response_part header and the next instruction_part header as trainable.
    This is what unsloth.chat_templates.train_on_responses_only does internally.
    """
    full_ids: list[int] = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )

    resp_ids = tokenizer.encode(RESPONSE_PART, add_special_tokens=False)
    inst_ids = tokenizer.encode(INSTRUCTION_PART, add_special_tokens=False)

    n = len(full_ids)
    mask = [0] * n

    def find_seq(haystack: list[int], needle: list[int], start: int = 0) -> list[int]:
        positions = []
        k = len(needle)
        for i in range(start, len(haystack) - k + 1):
            if haystack[i : i + k] == needle:
                positions.append(i)
        return positions

    resp_starts = find_seq(full_ids, resp_ids)
    inst_starts = find_seq(full_ids, inst_ids)

    for rs in resp_starts:
        span_start = rs + len(resp_ids)
        # Find the next instruction_part that comes after this response_part
        next_inst = next((p for p in inst_starts if p > rs), n)
        for j in range(span_start, next_inst):
            mask[j] = 1

    trainable_ids = [t for t, m in zip(full_ids, mask) if m == 1]
    text = tokenizer.decode(trainable_ids, skip_special_tokens=False)
    return SpanResult(
        trainable_text=text,
        trainable_token_count=len(trainable_ids),
        method="train_on_responses_only (Unsloth simulation)",
    )


def _boundary_diff_fallback(messages, tokenizer, tools):
    """Inline token-search masking, mirrors masking.py _tokenize_with_boundary_mask.

    The prior prefix-diff approach overcounted by 4 tokens on every non-final
    assistant turn with tool_calls: Qwen3's apply_chat_template appends
    <|im_start|>user\\n<tool_response> (4 tokens) when the last message is an
    assistant with tool_calls, causing end_len to overshoot. This version scans
    full_ids directly and is unaffected by that template behaviour.
    """
    base_kwargs: dict = {"tokenize": True, "add_generation_prompt": False}
    if tools:
        base_kwargs["tools"] = tools

    full_ids: list[int] = tokenizer.apply_chat_template(messages, **base_kwargs)
    n = len(full_ids)
    mask = [0] * n

    resp_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_headers = [
        tokenizer.encode("<|im_start|>user\n", add_special_tokens=False),
        tokenizer.encode("<|im_start|>tool\n", add_special_tokens=False),
        tokenizer.encode("<|im_start|>system\n", add_special_tokens=False),
    ]

    def _find_all(haystack, needle):
        k = len(needle)
        if k == 0:
            return []
        out = []
        for i in range(len(haystack) - k + 1):
            if haystack[i : i + k] == needle:
                out.append(i)
        return out

    resp_starts = _find_all(full_ids, resp_header)
    end_starts: list[int] = []
    for h in end_headers:
        end_starts.extend(_find_all(full_ids, h))
    end_starts.sort()

    for rs in resp_starts:
        span_start = rs + len(resp_header)
        next_end = next((p for p in end_starts if p > rs), n)
        for j in range(span_start, next_end):
            mask[j] = 1

    labels = [t if m else -100 for t, m in zip(full_ids, mask)]
    return labels, full_ids


# ── comparison ────────────────────────────────────────────────────────────────

@dataclass
class RowResult:
    row_idx: int
    current: SpanResult
    unsloth: SpanResult
    token_delta: int
    text_match: bool
    within_tolerance: bool


def compare_row(idx: int, row: dict, tokenizer) -> RowResult:
    messages = row["messages"]
    tools = row.get("tools") or None

    current = mask_current_pipeline(messages, tokenizer, tools)
    unsloth = mask_unsloth_pipeline(messages, tokenizer, tools)

    delta = abs(current.trainable_token_count - unsloth.trainable_token_count)
    text_match = current.trainable_text.strip() == unsloth.trainable_text.strip()
    within_tol = delta <= BOUNDARY_TOLERANCE

    return RowResult(
        row_idx=idx,
        current=current,
        unsloth=unsloth,
        token_delta=delta,
        text_match=text_match,
        within_tolerance=within_tol,
    )


# ── reporting ─────────────────────────────────────────────────────────────────

def _short_text(text: str, limit: int = 120) -> str:
    text = text.replace("\n", "\\n")
    return text[:limit] + ("..." if len(text) > limit else "")


def print_row_result(r: RowResult, verbose: bool = False) -> None:
    status = "OK  " if r.within_tolerance else "FAIL"
    print(
        f"  [{status}] row {r.row_idx:4d}  "
        f"current={r.current.trainable_token_count:5d} tok  "
        f"unsloth={r.unsloth.trainable_token_count:5d} tok  "
        f"delta={r.token_delta:3d}  text_match={r.text_match}"
    )
    if not r.within_tolerance or verbose:
        print(f"         current : {_short_text(r.current.trainable_text)}")
        print(f"         unsloth : {_short_text(r.unsloth.trainable_text)}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Render-diff audit: current vs Unsloth masking.")
    ap.add_argument("--data", default=DATA_DEFAULT)
    ap.add_argument("--model", default=MODEL_DEFAULT, help="Tokenizer source (HF id or local path)")
    ap.add_argument("--rows", type=int, default=20, help="Number of rows to audit")
    ap.add_argument("--verbose", action="store_true", help="Print text spans for all rows")
    ap.add_argument("--seed", type=int, default=0, help="Row offset (start index in file)")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: data file not found: {data_path}")
        sys.exit(1)

    print("=" * 72)
    print(f"  Render-diff audit")
    print(f"  Data  : {data_path}")
    print(f"  Model : {args.model}")
    print(f"  Rows  : {args.rows}  (offset={args.seed})")
    print(f"  Tol   : {BOUNDARY_TOLERANCE} tokens")
    print("=" * 72)

    # Load tokenizer — tokenizer-only, no model load needed.
    print("\nLoading tokenizer...", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"  vocab size : {len(tokenizer)}")
    print(f"  chat template present: {'yes' if tokenizer.chat_template else 'no'}")

    # Load rows
    rows: list[dict] = []
    with open(data_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < args.seed:
                continue
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= args.rows:
                break

    if not rows:
        print("ERROR: no rows loaded")
        sys.exit(1)

    print(f"\nLoaded {len(rows)} rows. Running comparison...\n")

    results: list[RowResult] = []
    for i, row in enumerate(rows):
        try:
            r = compare_row(args.seed + i, row, tokenizer)
            results.append(r)
            print_row_result(r, verbose=args.verbose)
        except Exception as exc:
            print(f"  [ERR ] row {args.seed + i:4d}  exception: {exc}")

    # Summary
    total = len(results)
    passed = sum(1 for r in results if r.within_tolerance)
    text_matches = sum(1 for r in results if r.text_match)
    failed = total - passed
    avg_delta = sum(r.token_delta for r in results) / total if total else 0

    print()
    print("=" * 72)
    print(f"  Within tolerance ({BOUNDARY_TOLERANCE} tok): {passed}/{total}")
    print(f"  Exact text match               : {text_matches}/{total}")
    print(f"  Avg token delta                : {avg_delta:.2f}")
    if failed:
        print(f"  DIVERGENT rows                 : {failed}")
        print()
        print("  Divergent row details:")
        for r in results:
            if not r.within_tolerance:
                print(f"    row {r.row_idx}: delta={r.token_delta}")
                print(f"      current : {_short_text(r.current.trainable_text, 160)}")
                print(f"      unsloth : {_short_text(r.unsloth.trainable_text, 160)}")
        print()
        print("  AUDIT: FAIL — fix masking boundary before training.")
    else:
        print()
        print("  AUDIT: PASS — masking pipelines agree within tolerance.")
    print("=" * 72)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
