"""Analyze BFCL multi-turn score JSONL for error-type rates."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path


def analyze(path: Path) -> dict:
    ctr: collections.Counter[str] = collections.Counter()
    parse_ok = 0
    total = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            if row.get("valid") is True:
                ctr["ok"] += 1
                parse_ok += 1
                continue
            et = row.get("error_type") or row.get("error") or "unknown"
            ctr[str(et)] += 1
            # Heuristic: decode/parse failures
            if "decode" in str(et).lower() or "parse" in str(et).lower():
                pass
            elif "empty_turn_model_response" in str(et):
                pass
            elif "force_terminated" in str(et) or "max_step" in str(et).lower():
                pass
    return {
        "file": str(path),
        "total": total,
        "ok": ctr.get("ok", 0),
        "counts": dict(ctr.most_common(20)),
        "parse_success_rate": ctr.get("ok", 0) / total if total else 0.0,
        "empty_turn_rate": ctr.get("multi_turn:empty_turn_model_response", 0) / total if total else 0.0,
        "force_terminated_rate": sum(
            v for k, v in ctr.items() if "force_terminated" in k or "max_step" in k.lower()
        ) / total if total else 0.0,
    }


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    for path in sorted(base.rglob("*multi_turn*_score.json")):
        r = analyze(path)
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
