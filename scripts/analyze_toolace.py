"""Analyze ToolACE raw trajectories and write annotated JSONL.

Pipeline:
  1. Read raw ToolACE JSONL (system + conversations format).
  2. Convert each row with _convert_toolace().
  3. Run analyze_trajectory() on the converted messages + tools.
  4. Write one annotated JSONL row per trajectory.
  5. Compute tus_percentile ranks across the passing subset.
  6. Print logging summary (RID, ESD, TUS, subset_type, exclusions).

Output format (one JSON object per line):

    {
      "messages": [...],      # unified OpenAI schema
      "tools":    [...],
      "analysis": {
          "source_dataset":   "toolace",
          "source_row_index": int,
          "source_row_hash":  str,
          "converter_version": "v1.0",
          ...                  # all TrajectoryAnalysis fields
      }
    }

Usage:
    python scripts/analyze_toolace.py
    python scripts/analyze_toolace.py --input data/toolace/raw/toolace.jsonl
    python scripts/analyze_toolace.py --output data/toolace/analyzed/toolace_analyzed.jsonl
    python scripts/analyze_toolace.py --stats-only
    python scripts/analyze_toolace.py --min-tus 0.30
    python scripts/analyze_toolace.py --min-tus 0.30 --output data/toolace/analyzed/toolace_highvalue.jsonl

Windows PowerShell:
    .\\venv\\Scripts\\python.exe scripts\\analyze_toolace.py
    .\\venv\\Scripts\\python.exe scripts\\analyze_toolace.py --min-tus 0.30
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

# ------------------------------------------------------------------
# Repository root on sys.path so local imports resolve.
# ------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from toolcall_lm.data.preprocess import _convert_toolace, _is_toolace
from toolcall_lm.data.toolace.analyzer import TrajectoryAnalysis, analyze_trajectory

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

CONVERTER_VERSION = "v1.0"
DEFAULT_INPUT = Path("data/toolace/raw/toolace.jsonl")
DEFAULT_OUTPUT = Path("data/toolace/analyzed/toolace_analyzed.jsonl")


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def _row_hash(row: dict) -> str:
    """Stable SHA-256 hash of the raw JSONL row (content identity)."""
    serialized = json.dumps(row, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _percentile(values: list[float], p: float) -> float:
    """Return the p-th percentile of a sorted list (linear interpolation)."""
    if not values:
        return 0.0
    sv = sorted(values)
    idx = (len(sv) - 1) * p / 100
    lo = int(idx)
    hi = min(lo + 1, len(sv) - 1)
    frac = idx - lo
    return sv[lo] + frac * (sv[hi] - sv[lo])


def _assign_percentile_ranks(
    records: list[dict],
) -> None:
    """Fill 'tus_percentile' in the analysis dict of every passing record, in-place."""
    passing = [
        (i, r["analysis"]["trajectory_utility_score"])
        for i, r in enumerate(records)
        if r["analysis"]["hard_criteria_passed"]
    ]
    if not passing:
        return

    tus_values = sorted(v for _, v in passing)
    n = len(tus_values)

    for idx, tus in passing:
        # Rank: fraction of passing rows with TUS <= this one
        rank = sum(1 for v in tus_values if v <= tus) / n
        records[idx]["analysis"]["tus_percentile"] = round(rank * 100)


# -------------------------------------------------------------------------
# Summary statistics
# -------------------------------------------------------------------------

def _print_summary(records: list[dict], n_parse_errors: int) -> None:
    """Print structured logging summary to stdout."""
    total = len(records) + n_parse_errors
    n_passing = sum(1 for r in records if r["analysis"]["hard_criteria_passed"])
    n_failing = len(records) - n_passing

    # Collect per-field distributions across all rows
    all_rid: list[float] = []
    all_esd: list[float] = []
    all_tus: list[float] = []
    subset_counts: dict[str, int] = {}
    excl_counts: dict[str, int] = {}
    tier_counts: dict[int, int] = {}

    for r in records:
        a = r["analysis"]
        all_rid.append(a["reinjection_density"])
        all_esd.append(a["esd"])
        all_tus.append(a["trajectory_utility_score"])
        stype = a["subset_type"]
        subset_counts[stype] = subset_counts.get(stype, 0) + 1
        tier = a["curriculum_tier"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        for reason in a["exclusion_reasons"]:
            code = reason.split(":")[0].strip()
            excl_counts[code] = excl_counts.get(code, 0) + 1

    usable_tus = [
        r["analysis"]["trajectory_utility_score"]
        for r in records
        if r["analysis"]["hard_criteria_passed"] and r["analysis"]["trajectory_utility_score"] >= 0.30
    ]

    log.info("=" * 65)
    log.info("TOOLACE TRAJECTORY ANALYSIS SUMMARY")
    log.info("=" * 65)
    log.info("Input rows:            %d", total)
    log.info("  Parse errors (E3):   %d  (%.1f%%)", n_parse_errors, 100 * n_parse_errors / max(1, total))
    log.info("  Hard criteria PASS:  %d  (%.1f%%)", n_passing, 100 * n_passing / max(1, len(records)))
    log.info("  Hard criteria FAIL:  %d  (%.1f%%)", n_failing, 100 * n_failing / max(1, len(records)))
    log.info("  TUS >= 0.30 (usable):%d  (%.1f%% of passing)", len(usable_tus), 100 * len(usable_tus) / max(1, n_passing))
    log.info("")

    # RID
    mean_rid = sum(all_rid) / len(all_rid) if all_rid else 0.0
    log.info("Reinjection Density (RID):")
    log.info("  mean=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  p90=%.3f",
             mean_rid,
             _percentile(all_rid, 25),
             _percentile(all_rid, 50),
             _percentile(all_rid, 75),
             _percentile(all_rid, 90))

    # ESD
    mean_esd = sum(all_esd) / len(all_esd) if all_esd else 0.0
    log.info("Effective Supervision Density (ESD):")
    log.info("  mean=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  p90=%.3f",
             mean_esd,
             _percentile(all_esd, 25),
             _percentile(all_esd, 50),
             _percentile(all_esd, 75),
             _percentile(all_esd, 90))
    if mean_esd < 0.4:
        log.warning(
            "Mean ESD=%.3f is below 0.4 — more than 60%% of assistant tokens are "
            "initial FC generation, not continuation supervision.", mean_esd
        )

    # TUS
    mean_tus = sum(all_tus) / len(all_tus) if all_tus else 0.0
    log.info("TUS distribution (all rows):")
    log.info("  mean=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  p90=%.3f  p99=%.3f",
             mean_tus,
             _percentile(all_tus, 25),
             _percentile(all_tus, 50),
             _percentile(all_tus, 75),
             _percentile(all_tus, 90),
             _percentile(all_tus, 99))
    log.info("")

    # subset_type counts
    log.info("subset_type distribution:")
    for stype, cnt in sorted(subset_counts.items(), key=lambda x: -x[1]):
        log.info("  %-26s %5d  (%.1f%%)", stype, cnt, 100 * cnt / max(1, len(records)))
    log.info("")

    # curriculum_tier
    log.info("curriculum_tier distribution:")
    for tier in sorted(tier_counts):
        cnt = tier_counts[tier]
        label = "FAIL" if tier == 0 else f"Tier {tier}"
        log.info("  %-8s %5d  (%.1f%%)", label, cnt, 100 * cnt / max(1, len(records)))
    log.info("")

    # exclusion reasons
    if excl_counts:
        log.info("Exclusion reason counts:")
        for code, cnt in sorted(excl_counts.items()):
            log.info("  %-6s %5d", code, cnt)
    log.info("")

    # Behavioral flag rates (across all rows)
    def _flag_rate(flag: str) -> float:
        n = sum(1 for r in records if r["analysis"].get(flag))
        return 100 * n / max(1, len(records))

    log.info("Behavioral flag rates:")
    for flag in (
        "has_tool_result", "has_assistant_continuation", "has_chained_call",
        "has_parallel_calls", "has_clarification", "has_error_recovery",
        "has_state_reuse", "has_delayed_constraint", "has_long_context",
        "bfcl_overlap_risk",
    ):
        log.info("  %-32s %.1f%%", flag, _flag_rate(flag))
    log.info("=" * 65)


# -------------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------------

def run(
    input_path: Path,
    output_path: Path | None,
    min_tus: float,
    stats_only: bool,
    max_rows: int | None,
) -> None:
    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    if output_path and not stats_only:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    n_parse_errors = 0
    n_skipped_non_toolace = 0

    log.info("Reading %s ...", input_path)
    with input_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            if max_rows is not None and line_no >= max_rows:
                break
            line = line.strip()
            if not line:
                continue

            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("Line %d: JSON decode error — %s", line_no, exc)
                n_parse_errors += 1
                continue

            if not _is_toolace(raw):
                n_skipped_non_toolace += 1
                continue

            row_hash = _row_hash(raw)

            try:
                converted = _convert_toolace(raw)
            except (ValueError, KeyError, TypeError) as exc:
                log.debug("Line %d: parse error — %s", line_no, exc)
                n_parse_errors += 1
                continue

            messages = converted.get("messages") or []
            tools = converted.get("tools") or []

            analysis = analyze_trajectory(messages, tools)
            analysis_dict = dataclasses.asdict(analysis)

            # Augment with provenance fields
            analysis_dict["source_dataset"] = "toolace"
            analysis_dict["source_row_index"] = line_no
            analysis_dict["source_row_hash"] = row_hash
            analysis_dict["converter_version"] = CONVERTER_VERSION

            records.append({"messages": messages, "tools": tools, "analysis": analysis_dict})

    if n_skipped_non_toolace:
        log.info("Skipped %d rows that failed the ToolACE heuristic (routed elsewhere).", n_skipped_non_toolace)
    log.info("Loaded %d rows (%d parse errors).", len(records), n_parse_errors)

    # Assign tus_percentile ranks across the hard-criteria-passing subset
    _assign_percentile_ranks(records)

    # Print summary
    _print_summary(records, n_parse_errors)

    if stats_only:
        log.info("--stats-only: skipping JSONL output.")
        return

    # Filter by min_tus if requested
    if min_tus > 0.0:
        before = len(records)
        records = [
            r for r in records
            if r["analysis"]["hard_criteria_passed"]
            and r["analysis"]["trajectory_utility_score"] >= min_tus
        ]
        log.info(
            "--min-tus=%.2f: kept %d / %d rows  (%.1f%%)",
            min_tus, len(records), before, 100 * len(records) / max(1, before),
        )

    if output_path is None:
        output_path = DEFAULT_OUTPUT
        if min_tus > 0.0:
            output_path = output_path.with_name(
                f"toolace_highvalue_tus{int(min_tus * 100):02d}.jsonl"
            )

    with output_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info("Wrote %d rows -> %s", len(records), output_path)


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze ToolACE trajectories and write annotated JSONL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input", "-i",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to raw ToolACE JSONL (default: {DEFAULT_INPUT})",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help=f"Output JSONL path (default: {DEFAULT_OUTPUT})",
    )
    p.add_argument(
        "--min-tus",
        type=float,
        default=0.0,
        metavar="SCORE",
        help="Only write rows with TUS >= SCORE and hard_criteria_passed=True. "
             "Use 0.30 for the recommended ToolACE_HighValue subset.",
    )
    p.add_argument(
        "--stats-only",
        action="store_true",
        help="Print summary statistics only; do not write JSONL output.",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        metavar="N",
        help="Process at most N rows (useful for quick smoke tests).",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Set log level to DEBUG.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    run(
        input_path=args.input,
        output_path=args.output,
        min_tus=args.min_tus,
        stats_only=args.stats_only,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
