"""Build Phase 1 training dataset (xLAM + ToolACE Tier-1 basic_reinjection).

This module creates a scientifically clean Phase 1 mixture artifact only.
No training, no oversampling, no curriculum scheduling.

Public functions
----------------
build_phase1_dataset(xlam_processed_path, toolace_train_path, output_path)
    Build and write the Phase 1 training JSONL.

verify_phase1_toolace_integrity(phase1_path)
    Re-analyze ToolACE rows in the Phase 1 JSONL for reinjection survival.
    Raises no exceptions; warns via logging and returns a metrics dict.
    Call this immediately after build_phase1_dataset() to confirm that
    the selection pipeline preserved the training signal.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any


log = logging.getLogger(__name__)


def _count_reinjection_cycles(messages: list[dict[str, Any]]) -> int:
    """Count (tool_turn → assistant_turn) consecutive pairs in messages."""
    count = 0
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and i > 0 and messages[i - 1].get("role") == "tool":
            count += 1
    return count


def _char_esd(messages: list[dict[str, Any]]) -> float:
    """Char-based Effective Supervision Density: asst_chars_after_tool / total_asst_chars."""
    total_asst = 0
    asst_after_tool = 0
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        text = str(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            text += str(fn.get("name") or "") + str(fn.get("arguments") or "")
        total_asst += len(text)
        if i > 0 and messages[i - 1].get("role") == "tool":
            asst_after_tool += len(text)
    return asst_after_tool / total_asst if total_asst > 0 else 0.0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _assistant_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        if m.get("content"):
            total += len(str(m.get("content")))
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            total += len(str(fn.get("name") or ""))
            total += len(str(fn.get("arguments") or ""))
    return total


def _extract_toolace_rows(toolace_train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for r in toolace_train_rows:
        a = r.get("analysis") or {}
        overlap = r.get("overlap") or {}
        # Exclusions: quarantine + hard-criteria-failed + non-phase1 class.
        if bool(overlap.get("quarantine")):
            continue
        if not bool(a.get("hard_criteria_passed")):
            continue
        if int(a.get("curriculum_tier") or 0) != 1:
            continue
        if str(a.get("subset_type") or "") != "basic_reinjection":
            continue
        kept.append(r)
    return kept


def _canonical_phase1_row(
    row: dict[str, Any],
    source_dataset: str,
) -> dict[str, Any]:
    analysis = row.get("analysis") or {}
    return {
        "messages": row.get("messages") or [],
        "tools": row.get("tools") or [],
        "source_dataset": source_dataset,
        "curriculum_tier": analysis.get("curriculum_tier"),
        "subset_type": analysis.get("subset_type"),
        "trajectory_utility_score": analysis.get("trajectory_utility_score"),
    }


def build_phase1_dataset(
    xlam_processed_path: str | Path,
    toolace_train_path: str | Path,
    output_path: str | Path,
    seed: int = 1234,
) -> dict[str, Any]:
    """Build exact Phase-1 train artifact.

    Behavior:
    1) Load xLAM rows
    2) Load ToolACE train rows
    3) Keep ToolACE only if curriculum_tier==1 and subset_type==basic_reinjection
    4) Exclude quarantine and hard-fail rows
    5) No oversampling
    6) Random interleave
    7) Preserve source metadata
    """
    xlam_rows = _read_jsonl(Path(xlam_processed_path))
    toolace_rows_raw = _read_jsonl(Path(toolace_train_path))
    toolace_rows = _extract_toolace_rows(toolace_rows_raw)

    phase_rows: list[dict[str, Any]] = []
    phase_rows.extend(_canonical_phase1_row(r, "xlam") for r in xlam_rows)
    phase_rows.extend(_canonical_phase1_row(r, "toolace") for r in toolace_rows)

    rng = random.Random(seed)
    rng.shuffle(phase_rows)
    _write_jsonl(Path(output_path), phase_rows)

    # Diagnostics
    xlam_count = len(xlam_rows)
    toolace_count = len(toolace_rows)
    total_count = len(phase_rows)

    xlam_asst_chars = sum(_assistant_chars(r.get("messages") or []) for r in xlam_rows)
    toolace_asst_chars = sum(_assistant_chars(r.get("messages") or []) for r in toolace_rows)
    total_asst_chars = xlam_asst_chars + toolace_asst_chars
    toolace_asst_frac = toolace_asst_chars / max(1, total_asst_chars)

    toolace_tus = [
        float((r.get("analysis") or {}).get("trajectory_utility_score") or 0.0)
        for r in toolace_rows
    ]
    toolace_rid = [
        float((r.get("analysis") or {}).get("reinjection_density") or 0.0)
        for r in toolace_rows
    ]
    toolace_esd = [
        float((r.get("analysis") or {}).get("esd") or 0.0)
        for r in toolace_rows
    ]
    mean_tus = sum(toolace_tus) / max(1, len(toolace_tus))
    mean_rid = sum(toolace_rid) / max(1, len(toolace_rid))
    mean_esd = sum(toolace_esd) / max(1, len(toolace_esd))

    tier_dist: dict[str, int] = {}
    for r in toolace_rows:
        k = str((r.get("analysis") or {}).get("curriculum_tier") or "unknown")
        tier_dist[k] = tier_dist.get(k, 0) + 1

    # Approx continuation-supervision fraction for whole phase set:
    # ToolACE assistant token share multiplied by ToolACE ESD.
    continuation_supervision_fraction = toolace_asst_frac * mean_esd

    log.info("Phase 1 dataset built at %s", output_path)
    log.info("xLAM rows: %d", xlam_count)
    log.info("ToolACE rows: %d", toolace_count)
    log.info("Total rows: %d", total_count)
    log.info("ToolACE assistant-token fraction: %.4f", toolace_asst_frac)
    log.info("ToolACE mean TUS: %.4f", mean_tus)
    log.info("ToolACE mean RID: %.4f", mean_rid)
    log.info("ToolACE mean ESD: %.4f", mean_esd)
    log.info("ToolACE curriculum distribution: %s", tier_dist)
    log.info(
        "Estimated continuation-supervision fraction (phase-level): %.4f",
        continuation_supervision_fraction,
    )

    warnings: list[str] = []
    if toolace_asst_frac > 0.08:
        w = "ToolACE assistant token fraction > 0.08"
        warnings.append(w)
        log.warning(w)
    if mean_esd < 0.35:
        w = "ToolACE mean ESD < 0.35"
        warnings.append(w)
        log.warning(w)
    if toolace_count < 100:
        w = "Tier 1 ToolACE count appears too small (<100)"
        warnings.append(w)
        log.warning(w)

    return {
        "output_path": str(output_path),
        "xlam_rows": xlam_count,
        "toolace_rows": toolace_count,
        "total_rows": total_count,
        "toolace_assistant_token_fraction": toolace_asst_frac,
        "toolace_mean_tus": mean_tus,
        "toolace_mean_rid": mean_rid,
        "toolace_mean_esd": mean_esd,
        "curriculum_distribution": tier_dist,
        "estimated_continuation_supervision_fraction": continuation_supervision_fraction,
        "warnings": warnings,
    }


def verify_phase1_toolace_integrity(phase1_path: str | Path) -> dict[str, Any]:
    """Re-analyze ToolACE rows in the Phase 1 JSONL for reinjection survival.

    This is a message-level structural check (no tokenizer required). It
    verifies that the selection and canonicalization pipeline preserved the
    reinjection cycles that caused each row to be selected in the first place.

    It does NOT measure post-tokenization truncation effects — those are
    tracked in dataset.py during build_datasets() via source_dataset tagging.

    Parameters
    ----------
    phase1_path:
        Path to the Phase 1 JSONL written by build_phase1_dataset().

    Returns
    -------
    dict with keys:
        n_toolace_rows, n_with_reinjection, pct_with_reinjection,
        pct_lost_reinjection, mean_esd, warnings
    """
    rows = _read_jsonl(Path(phase1_path))
    toolace_rows = [r for r in rows if r.get("source_dataset") == "toolace"]

    if not toolace_rows:
        log.warning("verify_phase1_toolace_integrity: no ToolACE rows found in %s", phase1_path)
        return {
            "n_toolace_rows": 0,
            "n_with_reinjection": 0,
            "pct_with_reinjection": 0.0,
            "pct_lost_reinjection": 0.0,
            "mean_esd": 0.0,
            "warnings": ["No ToolACE rows found in Phase 1 JSONL"],
        }

    n_with_reinjection = 0
    esd_values: list[float] = []

    for r in toolace_rows:
        messages: list[dict[str, Any]] = r.get("messages") or []
        cycles = _count_reinjection_cycles(messages)
        if cycles >= 1:
            n_with_reinjection += 1
        esd_values.append(_char_esd(messages))

    n = len(toolace_rows)
    mean_esd = sum(esd_values) / n if esd_values else 0.0
    pct_with = 100.0 * n_with_reinjection / n
    pct_lost = 100.0 - pct_with

    warnings: list[str] = []
    if pct_lost > 10.0:
        w = (
            f"{pct_lost:.1f}% of ToolACE Phase 1 rows lost their reinjection cycle "
            f"(threshold: 10%). The selection pipeline may have dropped tool-result turns."
        )
        warnings.append(w)
        log.warning(w)
    if mean_esd < 0.35:
        w = (
            f"Mean ESD {mean_esd:.3f} is below 0.35. More than 65% of ToolACE assistant "
            f"tokens are initial FC generation rather than result-conditioned continuation."
        )
        warnings.append(w)
        log.warning(w)

    log.info("Phase 1 ToolACE integrity verification:")
    log.info("  ToolACE rows checked      : %d", n)
    log.info("  With reinjection cycles   : %d  (%.1f%%)", n_with_reinjection, pct_with)
    log.info("  Degraded to single-turn   : %d  (%.1f%%)", n - n_with_reinjection, pct_lost)
    log.info("  Mean char-ESD             : %.3f", mean_esd)
    if not warnings:
        log.info("  Result: PASS — reinjection structure intact")
    else:
        log.warning("  Result: WARN — %d integrity issue(s) found", len(warnings))

    return {
        "n_toolace_rows": n,
        "n_with_reinjection": n_with_reinjection,
        "pct_with_reinjection": pct_with,
        "pct_lost_reinjection": pct_lost,
        "mean_esd": mean_esd,
        "warnings": warnings,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build ToolACE+xLAM Phase 1 training dataset.")
    p.add_argument(
        "--xlam-processed",
        type=Path,
        required=True,
        help="Path to processed xLAM JSONL.",
    )
    p.add_argument(
        "--toolace-train",
        type=Path,
        required=True,
        help="Path to contamination-aware ToolACE train JSONL.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/train/processed/train.jsonl"),
        help="Output phase1 JSONL path (default matches trainer.py expectation: "
             "data/train/processed/train.jsonl).",
    )
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _parse_args()
    build_phase1_dataset(
        xlam_processed_path=args.xlam_processed,
        toolace_train_path=args.toolace_train,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
