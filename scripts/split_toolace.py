"""Contamination-aware ToolACE split pipeline.

Pipeline
--------
1. Load analyzed ToolACE JSONL (output of analyze_toolace.py).
2. Load real BFCL evaluation queries and tool names from the local BFCL data.
3. Run contamination-aware cluster split (train / val / test / quarantine).
4. Export four JSONL files and a stats JSON to the output directory.
5. Print a concise summary to stdout.

This closes the broken pipeline link between analyze_toolace.py and
build_phase1_dataset.py.

Usage
-----
    python scripts/split_toolace.py
    python scripts/split_toolace.py \\
        --input  data/toolace/analyzed/toolace_analyzed.jsonl \\
        --bfcl-data-dir  data/bfcl/berkeley-function-call-leaderboard/data \\
        --output-dir  data/toolace/splits \\
        --train-ratio 0.90 --val-ratio 0.05 --test-ratio 0.05 \\
        --seed 1234

Windows PowerShell
------------------
    .\\venv\\Scripts\\python.exe scripts\\split_toolace.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.data.toolace.dedup import load_bfcl_eval_queries
from toolcall_lm.data.toolace.splitter import export_split_jsonl, run_contamination_aware_split

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

DEFAULT_INPUT = Path("data/toolace/analyzed/toolace_analyzed.jsonl")
DEFAULT_BFCL_DIR = Path("data/bfcl/berkeley-function-call-leaderboard/data")
DEFAULT_OUTPUT_DIR = Path("data/toolace/splits")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _dist(rows: list[dict], key: str) -> Counter:
    c: Counter = Counter()
    for r in rows:
        a = r.get("analysis") or {}
        c[str(a.get(key) or "unknown")] += 1
    return c


def _print_summary(split_result, bfcl_queries: list[str], bfcl_tools: list[str]) -> None:
    stats = split_result.stats
    purity = split_result.purity_report

    print()
    print("=" * 65)
    print("TOOLACE CONTAMINATION-AWARE SPLIT SUMMARY")
    print("=" * 65)
    print(f"BFCL test queries loaded  : {len(bfcl_queries):,}")
    print(f"BFCL tool names loaded    : {len(bfcl_tools):,}")
    print()

    # Quarantine
    n_q = stats.get("n_quarantine", len(split_result.quarantine))
    print(f"Quarantined (BFCL overlap): {n_q}")
    if split_result.quarantine:
        overlap_types: Counter = Counter()
        for r in split_result.quarantine:
            for ot in (r.get("overlap") or {}).get("overlap_types") or []:
                overlap_types[ot] += 1
        for ot, cnt in overlap_types.most_common():
            print(f"  {ot:<40} {cnt}")
    print()

    # Split sizes
    targets = stats.get("targets", {})
    actual = stats.get("actual_sizes", {})
    print("Split sizes (target -> actual):")
    for split_name in ("train", "val", "test"):
        t = targets.get(split_name, "?")
        a = actual.get(split_name, "?")
        print(f"  {split_name:<8} {t} → {a}")
    print()

    # subset_type breakdown per split
    print("subset_type distribution per split:")
    for split_name, rows in [
        ("train", split_result.train),
        ("val", split_result.val),
        ("test", split_result.test),
    ]:
        dist = _dist(rows, "subset_type")
        print(f"  {split_name}:")
        for st, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            print(f"    {st:<30} {cnt}")
    print()

    # Curriculum tier breakdown (train only)
    print("curriculum_tier distribution (train):")
    tier_dist = _dist(split_result.train, "curriculum_tier")
    for tier, cnt in sorted(tier_dist.items()):
        label = "FAIL" if tier == "0" else f"Tier {tier}"
        print(f"  {label:<12} {cnt}")
    print()

    # Purity report
    print("Split purity (leakage checks):")
    print(f"  Exact row-hash overlap         : {purity.exact_hash_overlap}")
    print(f"  Fingerprint family overlap     : {purity.fingerprint_overlap}")
    print(f"  Role-sequence overlap          : {purity.near_duplicate_role_overlap}")
    print(f"  Param-schema overlap           : {purity.identical_param_schema_overlap}")
    print(f"  BFCL quarantine in eval        : {purity.bfcl_quarantine_in_eval}")
    if purity.leaks:
        print("  LEAKS DETECTED:")
        for leak in purity.leaks:
            print(f"    WARNING: {leak}")
    else:
        print("  Result: CLEAN — no leakage detected")
    print()

    # n_clusters
    print(f"Clusters (for split assignment) : {stats.get('n_clusters', '?')}")
    print("=" * 65)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    input_path: Path,
    bfcl_data_dir: Path,
    output_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    semantic_threshold: float,
    seed: int,
) -> None:
    if not input_path.exists():
        log.error("Analyzed ToolACE JSONL not found: %s", input_path)
        log.error("Run first: python scripts/analyze_toolace.py --output %s", input_path)
        sys.exit(1)

    # 1. Load analyzed trajectories
    log.info("Loading analyzed ToolACE JSONL from %s ...", input_path)
    trajectories = _read_jsonl(input_path)
    log.info("Loaded %d trajectories", len(trajectories))

    # 2. Load real BFCL evaluation queries and tool names
    if not bfcl_data_dir.exists():
        log.error("BFCL data directory not found: %s", bfcl_data_dir)
        sys.exit(1)

    log.info("Loading BFCL evaluation queries from %s ...", bfcl_data_dir)
    bfcl_queries, bfcl_tools = load_bfcl_eval_queries(bfcl_data_dir)
    log.info(
        "Loaded %d unique BFCL queries and %d tool names",
        len(bfcl_queries),
        len(bfcl_tools),
    )
    if not bfcl_queries:
        log.error(
            "No BFCL queries found. "
            "Expected BFCL_v4_multi_turn_*.json files in %s",
            bfcl_data_dir,
        )
        sys.exit(1)

    # 3. Run contamination-aware split
    log.info(
        "Running contamination-aware split "
        "(train=%.2f val=%.2f test=%.2f seed=%d) ...",
        train_ratio, val_ratio, test_ratio, seed,
    )
    split_result = run_contamination_aware_split(
        trajectories=trajectories,
        bfcl_queries=bfcl_queries,
        bfcl_tools=bfcl_tools,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        semantic_threshold=semantic_threshold,
        seed=seed,
    )

    # 4. Export to JSONL files
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = export_split_jsonl(split_result, output_dir)
    log.info("Exported split files:")
    for name, path in paths.items():
        log.info("  %s: %s", name, path)

    # 5. Print summary
    _print_summary(split_result, bfcl_queries, bfcl_tools)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Contamination-aware ToolACE split pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input", "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Analyzed ToolACE JSONL (default: {DEFAULT_INPUT})",
    )
    p.add_argument(
        "--bfcl-data-dir",
        type=Path,
        default=DEFAULT_BFCL_DIR,
        help=f"Directory containing BFCL_v4_multi_turn_*.json files (default: {DEFAULT_BFCL_DIR})",
    )
    p.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for split JSONL files (default: {DEFAULT_OUTPUT_DIR})",
    )
    p.add_argument("--train-ratio", type=float, default=0.90)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--test-ratio", type=float, default=0.05)
    p.add_argument(
        "--semantic-threshold",
        type=float,
        default=0.72,
        help="Overlap score threshold above which a row is quarantined (default: 0.72)",
    )
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run(
        input_path=args.input,
        bfcl_data_dir=args.bfcl_data_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        semantic_threshold=args.semantic_threshold,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
