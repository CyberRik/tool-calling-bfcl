"""Blend an existing processed dataset with freshly generated synthetic data.

Steps:
  1. Preprocess raw synthetic JSONL files from --raw-dir through the standard
     normalise → validate pipeline (same as preprocess_data.py).
  2. Stream the validated synthetic rows together with the base processed rows.
  3. Shuffle deterministically by --seed.
  4. Write the blended output to --output.

After running, point your training config at the new file:
  data:
    train_file: data/train/processed/train_with_synthetic_v1.jsonl

Then resume training from the latest checkpoint.

Usage:
    python scripts/build_synthetic_blend.py \\
        --base data/train/processed/train_with_toolmind_10k.jsonl \\
        --output data/train/processed/train_with_synthetic_v1.jsonl \\
        [--raw-dir data/train/raw] \\
        [--seed 42]
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from toolcall_lm.data.preprocess import preprocess_directory
from toolcall_lm.utils.io import read_jsonl, write_jsonl
from toolcall_lm.utils.logging import setup_logging


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path,
        default=REPO_ROOT / "data/train/processed/train_with_toolmind_10k.jsonl",
        help="Base processed JSONL (already validated — used as-is).",
    )
    parser.add_argument(
        "--raw-dir", type=Path,
        default=REPO_ROOT / "data/train/raw",
        help="Directory of raw synthetic JSONL files to preprocess and blend.",
    )
    parser.add_argument(
        "--output", type=Path,
        required=True,
        help="Destination for the blended JSONL.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Validate inputs -------------------------------------------------------
    if not args.base.exists():
        print(f"ERROR: base file not found: {args.base}", file=sys.stderr)
        sys.exit(1)
    if not args.raw_dir.exists():
        print(f"ERROR: --raw-dir not found: {args.raw_dir}", file=sys.stderr)
        print("Run the generation scripts first to populate it.", file=sys.stderr)
        sys.exit(1)
    if not any(args.raw_dir.glob("*.jsonl")):
        print(f"ERROR: no .jsonl files in {args.raw_dir}", file=sys.stderr)
        sys.exit(1)

    # --- Step 1: preprocess synthetic raw files --------------------------------
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".jsonl")
    tmp_path = Path(tmp_name)
    import os
    os.close(tmp_fd)

    print(f"Preprocessing synthetic raw files from {args.raw_dir} …")
    try:
        stats = preprocess_directory(args.raw_dir, tmp_path)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"ERROR during preprocessing: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"  files processed  : {stats['files']}")
    print(f"  rows in          : {stats['total_in']}")
    print(f"  kept             : {stats['kept']}")
    print(f"  rejected         : {stats['rejected']}")
    if stats["rejection_reasons"]:
        print("  rejection reasons:")
        for reason, count in sorted(
            stats["rejection_reasons"].items(), key=lambda kv: -kv[1]
        ):
            print(f"    {count:5d}  {reason}")

    if stats["kept"] == 0:
        tmp_path.unlink(missing_ok=True)
        print(
            "WARNING: no synthetic examples passed validation.\n"
            "Output would be identical to the base — aborting.",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Step 2: load both datasets into memory, shuffle, write ---------------
    print(f"\nLoading base dataset: {args.base} …")
    base_rows: list[dict] = list(read_jsonl(args.base))
    print(f"  base rows        : {len(base_rows)}")

    synthetic_rows: list[dict] = list(read_jsonl(tmp_path))
    tmp_path.unlink(missing_ok=True)
    print(f"  synthetic rows   : {len(synthetic_rows)}")

    all_rows = base_rows + synthetic_rows
    random.Random(args.seed).shuffle(all_rows)

    print(f"\nWriting {len(all_rows)} rows to {args.output} …")
    written = write_jsonl(args.output, all_rows)
    print(f"Done. Wrote {written} rows.")

    rel = args.output.relative_to(REPO_ROOT) if args.output.is_relative_to(REPO_ROOT) else args.output
    print(f"\nNext step — update your training config:")
    print(f"  data:")
    print(f"    train_file: {rel}")


if __name__ == "__main__":
    main()
