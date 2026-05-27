"""Download and cache Team-ACE/ToolACE as a local JSONL file.

The raw file is written to data/toolace/raw/ (NOT to data/train/raw/).
This keeps ToolACE isolated from the current training pipeline until you
explicitly decide to include it.

ToolACE is a PUBLIC dataset (Apache 2.0). No HuggingFace token is required,
though one will be used if HUGGINGFACE_TOKEN is set in .env.

Why isolation matters for ToolACE:
  ToolACE contains multi-turn trajectories with tool-result reinjection and
  agentic continuation patterns. These properties must be audited before mixing
  with single-turn data (xLAM) to avoid contaminating multi-turn stability
  experiments. Inspect with scripts/inspect_toolace.py before promoting.

To include ToolACE in training (after auditing):
  1. Run this script to download and cache it.
  2. Inspect: python scripts/inspect_toolace.py
  3. Copy to data/train/raw/:
       cp data/toolace/raw/toolace.jsonl data/train/raw/toolace.jsonl
  4. Re-run preprocess: python scripts/preprocess_data.py --config configs/base.yaml
  The existing _convert_toolace() converter in preprocess.py handles the format.

Download behavior:
  - HuggingFace hub handles resumable download and caching in HF_HOME.
  - The JSONL export is written once. Re-running is a no-op unless --force.
  - The source is a single JSON array file (data.json, ~35 MB).

Usage (Windows PowerShell):
    scripts/download_toolace.ps1
    scripts/download_toolace.ps1 -Force
    scripts/download_toolace.ps1 -Limit 200

Usage (any OS):
    python scripts/download_toolace.py
    python scripts/download_toolace.py --force
    python scripts/download_toolace.py --limit 200   # quick sanity sample
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

HF_DATASET = "Team-ACE/ToolACE"
HF_DATA_FILE = "data.json"
HF_DATASET_URL = "https://huggingface.co/datasets/Team-ACE/ToolACE"
DEFAULT_OUT = REPO_ROOT / "data" / "toolace" / "raw" / "toolace.jsonl"

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    config: str = typer.Option(
        "configs/base.yaml",
        "--config",
        "-c",
        help="Path to YAML config (reads toolace.raw_cache if set).",
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Override output JSONL path. Defaults to toolace.raw_cache in config, "
        "or data/toolace/raw/toolace.jsonl.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite the output file even if it already exists.",
    ),
    limit: int = typer.Option(
        0,
        "--limit",
        help="If >0, only write the first N rows (useful for sanity checks).",
    ),
) -> None:
    output_path = _resolve_output_path(config, out)

    if output_path.exists() and not force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        typer.echo(
            f"Output already exists: {output_path}  ({size_mb:.1f} MB)\n"
            "Pass --force to overwrite."
        )
        raise typer.Exit(code=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    token = _get_hf_token()

    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
    except ImportError as e:
        typer.echo(
            "ERROR: huggingface-hub not installed.\n"
            "  pip install -r requirements-xlam.txt",
            err=True,
        )
        raise typer.Exit(code=1) from e

    typer.echo(f"Downloading {HF_DATA_FILE!r} from {HF_DATASET!r} ...")
    typer.echo("(Public dataset - no token required. HF_HOME cache used for resumable downloads.)\n")

    try:
        cached_path = Path(hf_hub_download(
            repo_id=HF_DATASET,
            filename=HF_DATA_FILE,
            repo_type="dataset",
            token=token,
        ))
    except Exception as e:
        typer.echo(f"ERROR: download failed: {e}", err=True)
        raise typer.Exit(code=1) from e

    typer.echo(f"Cached at: {cached_path}  ({cached_path.stat().st_size / 1024 / 1024:.1f} MB)")
    written = _export_json_to_jsonl(cached_path, output_path, limit=limit)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    typer.echo(f"\nDone. Wrote {written:,} rows ({size_mb:.1f} MB) to:\n  {output_path}")
    typer.echo(
        "\nNext steps:\n"
        "  Inspect raw trajectories : python scripts/inspect_toolace.py\n"
        "  Enable for training      : copy the file to data/train/raw/ then preprocess"
    )


def _export_json_to_jsonl(cached_json: Path, output_path: Path, limit: int) -> int:
    """Convert the Hub JSON array file to one-object-per-line JSONL.

    The raw file is written verbatim - NO normalization, NO field changes.
    This preserves the exact multi-turn structure for auditing.
    """
    typer.echo(f"Reading {cached_json} ...")
    with cached_json.open(encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        typer.echo(
            f"ERROR: expected a JSON array in {HF_DATA_FILE}, got {type(data).__name__}",
            err=True,
        )
        raise typer.Exit(code=1)

    total = len(data)
    n_write = min(total, limit) if limit > 0 else total
    typer.echo(f"Rows: {total:,}  |  Writing: {n_write:,}  ->  {output_path}\n")

    written = 0
    with output_path.open("w", encoding="utf-8") as out:
        for row in data:
            if limit > 0 and written >= limit:
                break
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            if written % 2000 == 0 or written == n_write:
                pct = written / n_write * 100
                typer.echo(f"  {written:>6,} / {n_write:,}  ({pct:.1f}%)")
    return written


def _get_hf_token() -> str | None:
    for key in ("HUGGINGFACE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    try:
        from huggingface_hub import get_token  # type: ignore[import]
        return get_token()
    except ImportError:
        return None


def _resolve_output_path(config_path: str, cli_out: Path | None) -> Path:
    if cli_out is not None:
        return cli_out.resolve() if not cli_out.is_absolute() else cli_out
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from toolcall_lm.utils.config import load_config, resolve_path  # noqa: PLC0415
        cfg = load_config(config_path)
        raw_cache = getattr(getattr(cfg, "toolace", None), "raw_cache", None)
        if raw_cache:
            return resolve_path(raw_cache)
    except Exception:
        pass
    return DEFAULT_OUT


if __name__ == "__main__":
    sys.exit(app())
