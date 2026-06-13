"""Pre-flight validation for the EXP4/EXP5 overlong-safe training blend.

The trainer (``unsloth_trainer.py``) only discovers a missing or mismatched
blend at model-load time, after the 4-bit base is already resident. These pure
helpers let a cheap pre-flight (``scripts/validate_exp5_blend.py``) catch the two
launch blockers earlier:

  * the blend file simply isn't there (it is assembled on the GB10 box; only the
    ``.manifest.json`` sidecar is committed), and
  * the cap the blend was prepared at (manifest ``max_seq_length``) drifts from
    the trainer's ``tokenizer.max_seq_length`` — which would make Unsloth blind-cut
    rows the pre-pass thought were safe.

Functions here are tokenizer-free so they are unit-testable without downloading a
model. The expensive re-tokenization acceptance gate lives in the CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def manifest_path_for(train_file: Path) -> Path:
    """Sidecar path written by ``prepare_exp5_blend.py`` (``<out>.manifest.json``)."""
    return train_file.with_suffix(train_file.suffix + ".manifest.json")


def load_manifest(train_file: Path) -> Optional[dict]:
    """Load the manifest sidecar for ``train_file``, or None if absent/unreadable."""
    mpath = manifest_path_for(train_file)
    if not mpath.exists():
        return None
    try:
        with open(mpath, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def check_existence(train_file: Path) -> list[str]:
    """Return problems about the blend file's presence/emptiness (empty == OK)."""
    problems: list[str] = []
    if not train_file.exists():
        problems.append(
            f"blend file not found: {train_file}\n"
            "  -> assemble it on the training box first, e.g.:\n"
            "     python scripts/prepare_exp5_blend.py --in <50k blend> "
            f"--out {train_file} --model Qwen/Qwen3-8B --max-seq-length <cap>"
        )
        return problems
    if train_file.stat().st_size == 0:
        problems.append(f"blend file is empty: {train_file}")
    return problems


def check_manifest(
    manifest: Optional[dict],
    expected_cap: int,
    *,
    actual_rows: Optional[int] = None,
) -> list[str]:
    """Validate the manifest against the trainer cap (empty list == OK).

    Args:
        manifest: parsed ``<out>.manifest.json`` (or None if missing).
        expected_cap: the trainer's ``tokenizer.max_seq_length``.
        actual_rows: if given, the row count actually present in the blend file;
            checked against the manifest's ``rows_written``.
    """
    problems: list[str] = []
    if manifest is None:
        problems.append(
            "manifest sidecar missing — cannot verify the blend was prepared at "
            f"the trainer cap ({expected_cap}). Re-run prepare_exp5_blend.py, which "
            "writes <out>.manifest.json."
        )
        return problems

    cap = manifest.get("max_seq_length")
    if cap is None:
        problems.append("manifest has no 'max_seq_length' field.")
    elif int(cap) != int(expected_cap):
        problems.append(
            f"SEQ MISMATCH: blend prepared at max_seq_length={cap} but the training "
            f"config uses tokenizer.max_seq_length={expected_cap}. Unsloth would "
            "blind-cut rows beyond the smaller cap. Re-prepare the blend at "
            f"{expected_cap} or set the config cap to {cap}."
        )

    dropped = int(manifest.get("dropped_cannot_fit", 0) or 0)
    if dropped > 0:
        # Informational, not fatal: the pre-pass intentionally drops rows that
        # cannot fit even minimally. Surface it so it is a conscious choice.
        problems.append(
            f"NOTE: {dropped} row(s) were dropped as un-fittable during prepare "
            "(see manifest 'dropped_by_source'). Acceptable per the survival study; "
            "flagged for visibility."
        )

    if actual_rows is not None:
        written = manifest.get("rows_written")
        if written is not None and int(written) != int(actual_rows):
            problems.append(
                f"ROW COUNT MISMATCH: blend file has {actual_rows} rows but manifest "
                f"records rows_written={written}. The file may be truncated or stale."
            )
    return problems


def count_jsonl_rows(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n
