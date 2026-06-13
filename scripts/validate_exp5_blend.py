"""Pre-flight gate for the EXP4/EXP5 Unsloth training blend.

Run BEFORE launching training so the two known launch blockers fail loudly here
(cheap) instead of after the 4-bit base is resident in the trainer (expensive):

  1. the blend file exists and is non-empty, and
  2. the cap it was prepared at (manifest max_seq_length) matches the config's
     tokenizer.max_seq_length (else Unsloth blind-cuts rows the pre-pass kept).

    python scripts/validate_exp5_blend.py -c configs/train_exp5_unsloth.yaml
    python scripts/validate_exp5_blend.py -c configs/train_exp5_unsloth.yaml --full

--full additionally re-tokenizes every row (downloads the tokenizer) and asserts
the prepare-pass acceptance gate: no row exceeds the cap, and every truncated row
still ends on an assistant target. Exits 0 on PASS, 1 on any hard failure.
"""

from __future__ import annotations

import sys

import typer

from toolcall_lm.data.blend_validation import (
    check_existence,
    check_manifest,
    count_jsonl_rows,
    load_manifest,
)
from toolcall_lm.utils.config import apply_env_overrides, load_config, resolve_path

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _render_len(messages, tokenizer, tools) -> int:
    return len(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
            return_dict=False,
        )
    )


def _full_retokenize_checks(train_file, cap: int, model_name: str) -> list[str]:
    """Re-tokenize every row; assert cap + truncated-row target integrity."""
    import json

    from transformers import AutoTokenizer

    typer.echo(f"  [full] loading tokenizer {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    problems: list[str] = []
    n_over = 0
    n_bad_target = 0
    max_len = 0
    with open(train_file, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            messages = row["messages"]
            tools = row.get("tools") or None
            ln = _render_len(messages, tokenizer, tools)
            max_len = max(max_len, ln)
            if ln > cap:
                n_over += 1
                if n_over <= 3:
                    problems.append(f"row {i}: render length {ln} > cap {cap}")
            if row.get("_overlong_truncated") and (
                not messages or messages[-1].get("role") != "assistant"
            ):
                n_bad_target += 1
                if n_bad_target <= 3:
                    problems.append(
                        f"row {i}: truncated row does not end on an assistant target"
                    )
    typer.echo(f"  [full] max render length = {max_len} (cap {cap})")
    if n_over:
        problems.append(f"{n_over} row(s) exceed the cap of {cap}.")
    if n_bad_target:
        problems.append(f"{n_bad_target} truncated row(s) lost their assistant target.")
    return problems


@app.command()
def main(
    config: str = typer.Option(..., "--config", "-c"),
    full: bool = typer.Option(False, "--full", help="Re-tokenize every row (slow)."),
    model: str = typer.Option(
        None, "--model", help="Tokenizer for --full (default: config model.name)."
    ),
):
    cfg = apply_env_overrides(load_config(config))

    train_file_cfg = cfg.data.get("train_file")
    if not train_file_cfg:
        typer.echo("FAIL: config has no data.train_file.")
        raise typer.Exit(1)
    train_file = resolve_path(train_file_cfg)
    expected_cap = int(cfg.tokenizer.max_seq_length)

    typer.echo("=" * 64)
    typer.echo("  EXP4/EXP5 blend pre-flight")
    typer.echo(f"  config     : {config}")
    typer.echo(f"  train_file : {train_file}")
    typer.echo(f"  cap (config): {expected_cap}")
    typer.echo("=" * 64)

    problems = check_existence(train_file)
    if problems:
        # No file -> nothing else can run; report and bail.
        for p in problems:
            typer.echo(f"  [FAIL] {p}")
        typer.echo("\nRESULT: FAIL")
        raise typer.Exit(1)

    actual_rows = count_jsonl_rows(train_file)
    typer.echo(f"  rows in blend : {actual_rows}")

    manifest = load_manifest(train_file)
    manifest_problems = check_manifest(manifest, expected_cap, actual_rows=actual_rows)

    # Separate informational NOTEs from hard failures.
    hard = [p for p in manifest_problems if not p.startswith("NOTE:")]
    notes = [p for p in manifest_problems if p.startswith("NOTE:")]

    if full:
        model_name = model or cfg.model.name
        hard += _full_retokenize_checks(train_file, expected_cap, model_name)

    for p in notes:
        typer.echo(f"  [note] {p}")
    for p in hard:
        typer.echo(f"  [FAIL] {p}")

    if hard:
        typer.echo("\nRESULT: FAIL")
        raise typer.Exit(1)
    typer.echo("\nRESULT: PASS — blend present and cap matches config.")
    raise typer.Exit(0)


if __name__ == "__main__":
    sys.exit(app())
