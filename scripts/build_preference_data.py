"""CLI: build DPO preference pairs from a processed SFT JSONL.

Optional Stage-2 (DPO) add-on. Reads a processed training JSONL (the same file
the model was SFT'd on), corrupts each ground-truth tool call into a
plausible-but-wrong variant, and writes pre-rendered preference triples.

The tokenizer/chat-template is loaded from ``cfg.model.name`` (the merged SFT
checkpoint) so chosen/rejected match the model's output format byte-for-byte.
CPU-only — no GPU required.

Usage:
    python scripts/build_preference_data.py \\
        --config configs/train_dpo.yaml \\
        --input data/train/processed/train_with_toolmind_10k.jsonl \\
        --out data/train/preference/dpo_pairs.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from transformers import AutoTokenizer

from toolcall_lm.data.preference_builder import build_preference_dataset, write_jsonl
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path
from toolcall_lm.utils.io import read_jsonl
from toolcall_lm.utils.logging import setup_logging

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    config: str = typer.Option(..., "--config", "-c"),
    input: str = typer.Option(
        "data/train/processed/train_with_toolmind_10k.jsonl", "--input", "-i",
        help="Processed SFT JSONL to derive preference pairs from.",
    ),
    out: str = typer.Option(
        "data/train/preference/dpo_pairs.jsonl", "--out", "-o",
        help="Output train JSONL. The val split is written alongside as *_val.jsonl.",
    ),
    max_rows: Optional[int] = typer.Option(None, "--max-rows", help="Cap input rows (for quick tests)."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Override data.split_seed."),
):
    setup_logging()
    cfg = load_config(config)
    # The tokenizer/chat-template MUST come from the merged SFT checkpoint named in
    # the config so chosen/rejected match the model's output format. apply_env_overrides()
    # honors the SFT BASE_MODEL env override, which would point this at the bare base
    # model instead — preserve the configured merged-checkpoint path.
    configured_model = cfg.model.name
    cfg = apply_env_overrides(cfg)
    cfg.model.name = configured_model

    input_path = resolve_path(input)
    if not input_path.exists():
        typer.echo(f"ERROR: input JSONL not found: {input_path}", err=True)
        raise typer.Exit(code=1)

    out_path = resolve_path(out)
    val_path = out_path.with_name(out_path.stem + "_val" + out_path.suffix)

    split_seed = seed if seed is not None else int(cfg.data.get("split_seed", 1234))
    val_fraction = float(cfg.data.get("val_fraction", 0.05))

    typer.echo(f"Loading tokenizer/chat-template from: {cfg.model.name}")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name, trust_remote_code=cfg.model.get("trust_remote_code", True)
    )

    typer.echo(f"Reading rows from: {input_path}")
    rows = list(read_jsonl(input_path))

    train_pairs, val_pairs, stats = build_preference_dataset(
        rows,
        tokenizer,
        seed=split_seed,
        val_fraction=val_fraction,
        max_rows=max_rows,
    )

    write_jsonl(train_pairs, out_path)
    write_jsonl(val_pairs, val_path)

    typer.echo("\n=== Preference build summary ===")
    typer.echo(f"  rows scanned          : {stats.rows_in}")
    typer.echo(f"  pairs produced        : {stats.pairs_out}")
    typer.echo(f"    -> train            : {len(train_pairs)}  ({out_path})")
    typer.echo(f"    -> val              : {len(val_pairs)}  ({val_path})")
    typer.echo(f"  skipped (no toolcall) : {stats.skipped_no_toolcall}")
    typer.echo(f"  skipped (no corrupt.) : {stats.skipped_no_corruption}")
    typer.echo(f"  skipped (render)      : {stats.skipped_render}")
    typer.echo(f"  skipped (identical)   : {stats.skipped_identical}")
    typer.echo("  per-strategy counts:")
    for strat, count in sorted(stats.per_strategy.items(), key=lambda kv: -kv[1]):
        typer.echo(f"    {count:7d}  {strat}")

    if stats.pairs_out == 0:
        typer.echo("No preference pairs produced — exiting non-zero.", err=True)
        raise typer.Exit(code=2)


if __name__ == "__main__":
    sys.exit(app())
