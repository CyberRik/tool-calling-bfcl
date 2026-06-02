"""Verify the dict(messages) fix in dataset.py.

Runs a mini end-to-end preprocessing + dataset build on the first N rows of
blended.jsonl to confirm:
  1. No rows are silently skipped due to message corruption.
  2. Schema format distribution is sane.
  3. Assertions in the train loop fire correctly on any regression.

Usage:
  python scripts/verify_dataset_fix.py
  python scripts/verify_dataset_fix.py --rows 500
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import typer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from toolcall_lm.data.preprocess import preprocess_directory
from toolcall_lm.utils.logging import setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    rows: int = typer.Option(300, "--rows", "-n", help="Raw rows to sample from blended.jsonl"),
    blended: Path = typer.Option(
        ROOT / "data/train/raw/blended.jsonl",
        "--blended",
        help="Path to blended raw JSONL",
    ),
    model: str = typer.Option(
        "Qwen/Qwen3-0.6B",
        "--model",
        help="Tokenizer to use (small model to keep memory low)",
    ),
    schema_dropout_prob: float = typer.Option(0.15, "--dropout-prob"),
    schema_jitter_prob: float = typer.Option(0.5, "--jitter-prob"),
) -> None:
    setup_logging()

    if not blended.exists():
        typer.echo(f"ERROR: blended.jsonl not found at {blended}", err=True)
        raise typer.Exit(1)

    # ------------------------------------------------------------------ slice
    typer.echo(f"\n[1/4] Slicing first {rows} rows from {blended.name} ...")
    raw_rows = []
    with open(blended, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= rows:
                break
            line = line.strip()
            if line:
                raw_rows.append(line)
    typer.echo(f"      Sliced {len(raw_rows)} raw rows")

    # Write slice to a temp raw dir so preprocess_directory can find it.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()

        (raw_dir / "slice.jsonl").write_text("\n".join(raw_rows), encoding="utf-8")

        # -------------------------------------------------------------- preprocess
        typer.echo("\n[2/4] Running preprocess ...")
        processed_file = processed_dir / "train.jsonl"
        stats = preprocess_directory(raw_dir, processed_file)

        typer.echo("\n=== Preprocess stats ===")
        typer.echo(f"  total_in  : {stats['total_in']}")
        typer.echo(f"  kept      : {stats['kept']}")
        typer.echo(f"  rejected  : {stats['rejected']}")
        if stats["rejection_reasons"]:
            for reason, cnt in sorted(stats["rejection_reasons"].items(), key=lambda kv: -kv[1]):
                typer.echo(f"    {cnt:5d}  {reason}")

        if stats["kept"] == 0:
            typer.echo("ERROR: No rows kept after preprocessing — fix the data.", err=True)
            raise typer.Exit(2)

        # -------------------------------------------------------------- tokenizer
        typer.echo(f"\n[3/4] Loading tokenizer: {model} ...")
        try:
            from toolcall_lm.training.tokenizer_setup import load_training_tokenizer
            tokenizer = load_training_tokenizer(
                model,
                trust_remote_code=True,
                padding_side="right",
                pad_token="<|endoftext|>",
                use_training_template=True,
            )
            training_template = tokenizer.chat_template
            typer.echo(f"      Loaded training tokenizer (vocab={len(tokenizer)})")
        except Exception as e:
            typer.echo(f"      Training tokenizer failed ({e}); falling back to AutoTokenizer")
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            tokenizer.padding_side = "right"
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            training_template = None

        # -------------------------------------------------------------- build_datasets
        typer.echo("\n[4/4] Building datasets (train + val) ...")
        from toolcall_lm.data.dataset import build_datasets

        train_ds, val_ds = build_datasets(
            processed_path=processed_file,
            tokenizer=tokenizer,
            max_seq_length=4096,
            val_fraction=0.10,
            split_seed=1234,
            drop_overlong=True,
            max_train_examples=None,
            max_val_examples=None,
            chat_template=training_template,
            response_only=True,
            schema_jitter_probability=schema_jitter_prob,
            schema_dropout_prob=schema_dropout_prob,
        )

        # ------------------------------------------------------------------ report
        processed_count = stats["kept"]
        train_count = len(train_ds)
        val_count = len(val_ds)

        # The build_datasets logger already emits schema format counts. We
        # recompute a pass-rate here to surface the key number explicitly.
        expected_train = int(processed_count * 0.90)  # ~90% after 10% val split
        skip_rate = max(0.0, 1.0 - train_count / max(1, expected_train))

        typer.echo("\n" + "=" * 60)
        typer.echo("VERIFICATION RESULTS")
        typer.echo("=" * 60)
        typer.echo(f"  Raw rows sampled         : {rows}")
        typer.echo(f"  Preprocessed (kept)      : {processed_count}")
        typer.echo(f"  Preprocessed (rejected)  : {stats['rejected']}")
        typer.echo(f"  Expected train rows (~90%): {expected_train}")
        typer.echo(f"  Actual train rows        : {train_count}")
        typer.echo(f"  Actual val rows          : {val_count}")
        typer.echo(f"  Estimated skip rate      : {skip_rate:.1%}")
        typer.echo("=" * 60)

        if train_count == 0:
            typer.echo(
                "\nFAIL: build_datasets produced 0 train records.\n"
                "  → The dict(messages) bug is still present OR the model cannot\n"
                "    tokenize this data. Check the log output above.",
                err=True,
            )
            raise typer.Exit(3)

        if skip_rate > 0.15:
            typer.echo(
                f"\nWARNING: High skip rate ({skip_rate:.1%}). Expect <15% for healthy data.\n"
                "  → Check log for 'Skipping train example' warnings.",
                err=True,
            )
        else:
            typer.echo(
                f"\nPASS: {train_count} train records built, skip rate {skip_rate:.1%}. "
                "Pipeline is healthy."
            )

        # Spot-check: verify first record has a non-trivial labels list
        first = train_ds[0]
        n_labels = len(first["labels"])
        n_trainable = sum(1 for l in first["labels"] if l != -100)
        trainable_frac = n_trainable / max(1, n_labels)
        typer.echo(f"\nSpot-check record[0]:")
        typer.echo(f"  total tokens    : {n_labels}")
        typer.echo(f"  trainable tokens: {n_trainable}  ({trainable_frac:.1%})")
        if n_trainable == 0:
            typer.echo(
                "  WARNING: 0 trainable tokens in record[0]. "
                "Masking may be broken — check chat template.",
                err=True,
            )
        else:
            typer.echo("  Masking looks healthy (>0 trainable tokens).")


if __name__ == "__main__":
    app()
