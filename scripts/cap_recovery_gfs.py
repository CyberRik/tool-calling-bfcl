"""Down-sample the GorillaFileSystem recovery set to a balanced, capped subset.

The original `data/train/raw/synthetic_recovery_multistep.jsonl` is 15k rows but
only 5 distinct trajectory skeletons (each ~3k copies), 100% GorillaFileSystem.
Left at full weight it would dominate the EXP6 blend and over-fit file-system
navigation. This caps it to ~N rows, balanced across the 5 skeletons, so it
contributes file-system recovery signal without drowning the other 7 backends.

Usage:
    python scripts/cap_recovery_gfs.py \
        --in  data/train/raw/synthetic_recovery_multistep.jsonl \
        --out data/train/raw/recovery_gfs_capped.jsonl \
        --target 2500 --seed 42
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def _sig(row: dict) -> tuple:
    return tuple(
        c["function"]["name"]
        for m in row["messages"]
        if m.get("tool_calls")
        for c in m["tool_calls"]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--target", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    by_sig: dict[tuple, list[dict]] = collections.defaultdict(list)
    with open(args.in_path) as fh:
        for line in fh:
            row = json.loads(line)
            by_sig[_sig(row)].append(row)

    sigs = sorted(by_sig)
    per = max(1, args.target // len(sigs))
    picked: list[dict] = []
    for sig in sigs:
        bucket = by_sig[sig]
        rng.shuffle(bucket)
        take = bucket[: min(per, len(bucket))]
        for r in take:
            r["source_dataset"] = "recovery_gfs"
        picked.extend(take)

    rng.shuffle(picked)
    picked = picked[: args.target]

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as fh:
        for r in picked:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dist = collections.Counter(_sig(r) for r in picked)
    print(f"Capped {sum(len(v) for v in by_sig.values())} -> {len(picked)} rows "
          f"across {len(sigs)} skeletons (~{per}/skeleton).")
    for sig, c in dist.most_common():
        print(f"  {c:5d}  {sig}")
    print(f"Output: {args.out_path}")


if __name__ == "__main__":
    main()
