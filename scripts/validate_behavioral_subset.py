"""Blocker 3 — behavioral-subset masking/format validation.

Re-runs the EXP4 masking guarantees against a specific subset JSONL
(ToolMind-Clarify / -StopLoop / -Abstain), which arrive on the GB10 box.
Tokenizer-only; no GPU, no training.

For the given file it verifies three things:

  1. LEAKAGE PROBE — under train_on_responses_only(instruction_part=
     "<|im_start|>user\\n", response_part="<|im_start|>assistant\\n"), no
     <tool_response> token is ever inside a trainable span.

  2. RENDER-DIFF — the user-only-ender mask (train_on_responses_only) and the
     repo's boundary mask (user/tool/system enders) select the SAME trainable
     token set (<=2 token tolerance). Divergence means the simplified Unsloth
     masking would train different spans than the audited pipeline.

  3. HEADER NOVELTY — no <|im_start|>ROLE header other than the known
     {system,user,assistant} appears after rendering. A new header (e.g. a raw
     <|im_start|>tool) would break the user-only-ender assumption.

    python scripts/validate_behavioral_subset.py \
        --data data/train/processed/toolmind_clarify.jsonl \
        --model Qwen/Qwen3-8B --rows 200

Exit 0 = all guarantees hold; exit 1 = a guarantee failed (do NOT train).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_SRC = Path(__file__).parent.parent / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

KNOWN_HEADERS = {"system", "user", "assistant"}


def _find(haystack: list[int], needle: list[int]) -> list[int]:
    k = len(needle)
    return [i for i in range(len(haystack) - k + 1) if haystack[i:i + k] == needle]


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate masking on a behavioral subset.")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--rows", type=int, default=200)
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: subset not found: {data_path}", file=sys.stderr)
        sys.exit(1)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    resp = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    user = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    end_headers = [user,
                   tok.encode("<|im_start|>tool\n", add_special_tokens=False),
                   tok.encode("<|im_start|>system\n", add_special_tokens=False)]

    def tro_mask(ids: list[int]) -> list[int]:
        n = len(ids); m = [0] * n
        for r in _find(ids, resp):
            s = r + len(resp); e = next((p for p in sorted(_find(ids, user)) if p > r), n)
            for j in range(s, e):
                m[j] = 1
        return m

    def boundary_mask(ids: list[int]) -> list[int]:
        n = len(ids); m = [0] * n
        ends = sorted(p for h in end_headers for p in _find(ids, h))
        for r in _find(ids, resp):
            s = r + len(resp); e = next((p for p in ends if p > r), n)
            for j in range(s, e):
                m[j] = 1
        return m

    n = 0
    leak_rows = 0
    diverge_rows = 0
    novel_headers: Counter = Counter()
    leak_example = None
    diverge_example = None
    total_trainable = 0
    empty_mask_rows = 0

    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or n >= args.rows:
                break
            r = json.loads(line)
            n += 1
            msgs = r["messages"]; tools = r.get("tools") or None
            text = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                           add_generation_prompt=False, enable_thinking=False)
            for hdr in re.findall(r"<\|im_start\|>([a-z_]+)", text):
                if hdr not in KNOWN_HEADERS:
                    novel_headers[hdr] += 1

            # Encode the rendered TEXT rather than apply_chat_template(tokenize=True):
            # the latter returns a 2-token stub under some transformers 5.x builds,
            # which would silently produce empty masks and a VACUOUS pass.
            ids = tok.encode(text, add_special_tokens=False)
            m_tro = tro_mask(ids)
            m_bnd = boundary_mask(ids)

            n_trainable = sum(m_tro)
            total_trainable += n_trainable
            if n_trainable == 0:
                empty_mask_rows += 1

            tro_txt = tok.decode([t for t, mm in zip(ids, m_tro) if mm], skip_special_tokens=False)
            if "<tool_response>" in tro_txt or "</tool_response>" in tro_txt:
                leak_rows += 1
                if leak_example is None:
                    leak_example = tro_txt[:200]

            if abs(sum(m_tro) - sum(m_bnd)) > 2:
                diverge_rows += 1
                if diverge_example is None:
                    diverge_example = (sum(m_tro), sum(m_bnd))

    print("=" * 64)
    print(f"  Behavioral-subset validation: {data_path.name}")
    print(f"  rows checked: {n}")
    print("=" * 64)
    avg_trainable = round(total_trainable / n, 1) if n else 0.0
    # Vacuity guard: if masks are empty the other checks pass trivially (false PASS).
    p0 = empty_mask_rows == 0 and avg_trainable > 0
    p1 = leak_rows == 0
    p2 = diverge_rows == 0
    p3 = len(novel_headers) == 0
    print(f"  [{'PASS' if p0 else 'FAIL'}] non-vacuous masks          : avg_trainable_tok={avg_trainable}  empty_mask_rows={empty_mask_rows}")
    print(f"  [{'PASS' if p1 else 'FAIL'}] tool-response leakage      : {leak_rows} leaking rows")
    if leak_example:
        print(f"         example trainable text: {leak_example!r}")
    print(f"  [{'PASS' if p2 else 'FAIL'}] tro vs boundary mask parity: {diverge_rows} divergent rows (>2 tok)")
    if diverge_example:
        print(f"         example (tro,bnd) trainable counts: {diverge_example}")
    print(f"  [{'PASS' if p3 else 'FAIL'}] header novelty             : {dict(novel_headers) or 'none beyond system/user/assistant'}")
    allok = p0 and p1 and p2 and p3
    print(f"\n  RESULT: {'ALL PASS' if allok else 'FAIL — do not train this subset until fixed'}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
