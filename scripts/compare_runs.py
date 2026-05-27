"""CLI: compare two BFCL summary.json files."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from toolcall_lm.eval.compare_runs import compare

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def main(
    baseline: str = typer.Option(..., "--baseline", "-b",
                                 help="path to baseline summary.json"),
    candidate: str = typer.Option(..., "--candidate", "-c",
                                  help="path to candidate summary.json"),
):
    compare(Path(baseline), Path(candidate))


if __name__ == "__main__":
    sys.exit(app())
