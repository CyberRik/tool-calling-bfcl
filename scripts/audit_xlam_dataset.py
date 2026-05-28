"""Audit training data for the controlled xLAM-only experiment.

Checks:
  - raw/ contains only xlam.jsonl (no ToolACE, no toy contamination)
  - processed row counts and schema validity
  - duplicate content hashes
  - turn distribution (xLAM should be single-turn)
  - optional token stats + assistant-trainable fraction (requires model download)

Usage:
    python scripts/audit_xlam_dataset.py
    python scripts/audit_xlam_dataset.py --token-stats
    python scripts/audit_xlam_dataset.py --token-stats --sample 2000
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import typer
from dotenv import load_dotenv

from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path

load_dotenv()
app = typer.Typer(add_completion=False, no_args_is_help=False)

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_RAW = {"toolace.jsonl", "toy.jsonl"}
# Accepted xLAM raw filenames (staging copy may keep the HF download name).
XLAM_RAW_NAMES = {"xlam.jsonl", "xlam-function-calling-60k.jsonl"}


@app.command()
def main(
    config: str = typer.Option("configs/base.yaml", "--config", "-c"),
    token_stats: bool = typer.Option(
        False,
        "--token-stats",
        help="Tokenize a sample with the training tokenizer (downloads Qwen3-8B tokenizer).",
    ),
    sample: int = typer.Option(
        2000,
        "--sample",
        help="Max processed rows for token stats (0 = all).",
    ),
) -> None:
    cfg = apply_env_overrides(load_config(config))
    raw_dir = resolve_path(cfg.paths.train_raw)
    proc_path = resolve_path(cfg.paths.train_processed) / "train.jsonl"

    typer.echo("\n=== xLAM dataset audit ===\n")

    # ---- Raw directory ----
    typer.echo(f"Raw dir: {raw_dir}")
    if not raw_dir.exists():
        typer.echo("ERROR: raw dir missing", err=True)
        raise typer.Exit(1)

    raw_files = sorted(raw_dir.glob("*.jsonl"))
    for f in raw_files:
        n = sum(1 for line in open(f, encoding="utf-8") if line.strip())
        typer.echo(f"  {f.name}: {n:,} lines")

    bad_raw = [f.name for f in raw_files if f.name in FORBIDDEN_RAW]
    non_xlam = [f.name for f in raw_files if f.name not in XLAM_RAW_NAMES]
    if bad_raw:
        typer.echo(f"  FAIL forbidden files present: {bad_raw}", err=True)
        raise typer.Exit(2)
    if non_xlam:
        typer.echo(f"  FAIL non-xLAM raw files present: {non_xlam}", err=True)
        raise typer.Exit(2)
    if not raw_files:
        typer.echo("  FAIL no .jsonl files in train/raw", err=True)
        raise typer.Exit(2)
    typer.echo("  OK raw/ is xLAM-only")

    # ---- Processed ----
    if not proc_path.exists():
        typer.echo(f"\nProcessed file missing: {proc_path}", err=True)
        typer.echo("Run: python scripts/preprocess_data.py -c configs/base.yaml")
        raise typer.Exit(1)

    typer.echo(f"\nProcessed: {proc_path}")
    n_proc = 0
    malformed = 0
    turn_hist: Counter[int] = Counter()
    content_hashes: dict[str, int] = {}
    dup_content = 0
    toolace_hits = 0
    multi_turn = 0

    for line in open(proc_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n_proc += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue

        msgs = row.get("messages", [])
        turn_hist[len(msgs)] += 1
        if len(msgs) > 2:
            multi_turn += 1

        blob = json.dumps(msgs, sort_keys=True)
        h = hashlib.sha256(blob.encode()).hexdigest()[:16]
        if h in content_hashes:
            dup_content += 1
        content_hashes[h] = content_hashes.get(h, 0) + 1

        if "toolace" in json.dumps(row).lower():
            toolace_hits += 1

    typer.echo(f"  rows           : {n_proc:,}")
    typer.echo(f"  malformed      : {malformed}")
    typer.echo(f"  duplicate hash : {dup_content}")
    typer.echo(f"  toolace refs   : {toolace_hits}")
    typer.echo(f"  multi-turn (>2): {multi_turn}")
    typer.echo(f"  turn counts    : {dict(sorted(turn_hist.items()))}")

    expected_xlam = 60_000
    if n_proc != expected_xlam:
        typer.echo(
            f"  WARN row count {n_proc:,} != expected {expected_xlam:,} "
            "(re-run preprocess after fixing raw/)",
        )
    else:
        typer.echo("  OK processed row count matches xLAM 60k")

    if malformed or toolace_hits or multi_turn:
        typer.echo("  FAIL processed data quality checks", err=True)
        raise typer.Exit(3)

    # ---- Token stats (optional) ----
    if token_stats:
        typer.echo("\n=== Token statistics (sample) ===")
        _token_stats(cfg, proc_path, sample)

    typer.echo("\nAudit complete.\n")


def _token_stats(cfg, proc_path: Path, sample: int) -> None:
    from toolcall_lm.data.masking import tokenize_conversation
    from toolcall_lm.training.tokenizer_setup import load_training_tokenizer

    tokenizer = load_training_tokenizer(
        cfg.model.name,
        trust_remote_code=cfg.model.trust_remote_code,
        padding_side=cfg.tokenizer.padding_side_train,
        pad_token=cfg.tokenizer.get("pad_token", "<|endoftext|>"),
        use_training_template=True,
    )
    template = tokenizer.chat_template
    max_len = cfg.tokenizer.max_seq_length

    lengths: list[int] = []
    trainable_fracs: list[float] = []
    skipped = 0
    n = 0

    for line in open(proc_path, encoding="utf-8"):
        if sample > 0 and n >= sample:
            break
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        msgs = row["messages"]
        tools = row.get("tools")
        try:
            packed = tokenize_conversation(
                msgs, tokenizer, tools=tools, chat_template=template
            )
        except Exception:
            skipped += 1
            n += 1
            continue

        iids = packed["input_ids"]
        labels = packed["labels"]
        n_train = sum(1 for l in labels if l != -100)
        lengths.append(len(iids))
        if len(iids):
            trainable_fracs.append(n_train / len(iids))
        n += 1

    if not lengths:
        typer.echo("  No tokenized examples", err=True)
        return

    over = sum(1 for L in lengths if L > max_len)
    typer.echo(f"  sampled           : {len(lengths)} (skipped {skipped})")
    typer.echo(f"  seq_len median    : {statistics.median(lengths):.0f}")
    typer.echo(f"  seq_len p95       : {sorted(lengths)[int(0.95 * len(lengths))]}")
    typer.echo(f"  seq_len max       : {max(lengths)}")
    typer.echo(f"  over max_seq ({max_len}): {over}")
    typer.echo(
        f"  trainable frac    : median={statistics.median(trainable_fracs):.3f} "
        f"min={min(trainable_fracs):.3f} max={max(trainable_fracs):.3f}"
    )
    low = sum(1 for f in trainable_fracs if f < 0.05)
    typer.echo(f"  low density (<5%): {low}/{len(trainable_fracs)}")


if __name__ == "__main__":
    sys.exit(app())
