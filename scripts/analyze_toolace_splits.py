"""Generate dataset diagnostics after contamination-aware splitting.

Inputs:
- toolace_train.jsonl
- toolace_val.jsonl
- toolace_test.jsonl
- toolace_quarantine.jsonl

Outputs:
- toolace_report.json
- toolace_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from toolcall_lm.data.toolace.diagnostics import generate_dataset_report, save_report_files


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_split_dir(split_dir: Path) -> dict:
    return {
        "train": _read_jsonl(split_dir / "toolace_train.jsonl"),
        "val": _read_jsonl(split_dir / "toolace_val.jsonl"),
        "test": _read_jsonl(split_dir / "toolace_test.jsonl"),
        "quarantine": _read_jsonl(split_dir / "toolace_quarantine.jsonl"),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze ToolACE split outputs and generate diagnostics reports.")
    p.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/toolace/splits"),
        help="Directory containing toolace_train/val/test/quarantine JSONL files.",
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=Path("data/toolace/splits/toolace_report.json"),
        help="Path to JSON diagnostics report.",
    )
    p.add_argument(
        "--md-out",
        type=Path,
        default=Path("data/toolace/splits/toolace_report.md"),
        help="Path to Markdown diagnostics report.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    splits = _load_split_dir(args.split_dir)
    total = sum(len(v) for v in splits.values())
    if total == 0:
        raise SystemExit(f"No rows found under split dir: {args.split_dir}")

    report = generate_dataset_report(splits)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    save_report_files(report, str(args.json_out), str(args.md_out))

    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.md_out}")
    print(
        "Rows loaded - train: {train}, val: {val}, test: {test}, quarantine: {quarantine}".format(
            train=len(splits["train"]),
            val=len(splits["val"]),
            test=len(splits["test"]),
            quarantine=len(splits["quarantine"]),
        )
    )


if __name__ == "__main__":
    main()
