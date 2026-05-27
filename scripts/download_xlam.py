"""Download and cache Salesforce/xlam-function-calling-60k as a local JSONL file.

The raw file is written to data/xlam/raw/ (NOT to data/train/raw/).
This keeps xLAM isolated from the current training pipeline until you
explicitly decide to include it.

To include xLAM in training:
  1. Run this script to download and cache it.
  2. Inspect it: python scripts/inspect_xlam.py
  3. Copy (or symlink) the output JSONL into data/train/raw/:
       cp data/xlam/raw/xlam-function-calling-60k.jsonl data/train/raw/
  4. Re-run preprocess: make preprocess
  The existing _convert_xlam() converter in preprocess.py handles the format.

Download behavior:
  - HuggingFace datasets library handles resumable download and caching in
    HF_HOME (set in .env; defaults to ~/.cache/huggingface).
  - The JSONL export is written once. Re-running with --force overwrites it.
  - Without --force the script exits early if the file already exists.

Usage:
    python scripts/download_xlam.py
    python scripts/download_xlam.py --config configs/base.yaml
    python scripts/download_xlam.py --out data/xlam/raw/xlam-function-calling-60k.jsonl
    python scripts/download_xlam.py --force
    python scripts/download_xlam.py --limit 500   # quick sanity sample
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Repo-root resolution (same pattern as other scripts in this repo)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

_GATED_DATASET_URL = (
    "https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k"
)
DEFAULT_OUT = REPO_ROOT / "data" / "xlam" / "raw" / "xlam-function-calling-60k.jsonl"
HF_DATASET = "Salesforce/xlam-function-calling-60k"
HF_DATA_FILE = "xlam_function_calling_60k.json"

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    config: str = typer.Option(
        "configs/base.yaml",
        "--config",
        "-c",
        help="Path to YAML config (used to read xlam.raw_cache if set).",
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Override output JSONL path. Defaults to xlam.raw_cache in config, "
        "or data/xlam/raw/xlam-function-calling-60k.jsonl.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite the output file even if it already exists.",
    ),
    limit: int = typer.Option(
        0,
        "--limit",
        help="If >0, only write the first N rows (useful for quick sanity checks).",
    ),
    split: str = typer.Option(
        "train",
        "--split",
        help="HuggingFace dataset split to download.",
    ),
) -> None:
    # Resolve output path: CLI --out > config xlam.raw_cache > default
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
    if not token:
        typer.echo(
            "ERROR: no HuggingFace token found.\n"
            "  Set HUGGINGFACE_TOKEN in .env (repo root) or run: huggingface-cli login",
            err=True,
        )
        raise typer.Exit(code=1)

    _apply_hf_token(token)
    username = _verify_hub_login(token)
    typer.echo(f"HuggingFace token OK (user: {username}). Checking dataset access ...")
    _verify_dataset_access(token)

    typer.echo(
        f"\nDownloading {HF_DATA_FILE!r} from {HF_DATASET!r} ...\n"
        "(HF_HOME cache is used for resumable downloads.)\n"
    )

    cached_json = _download_hub_json(token)
    written = _export_json_to_jsonl(cached_json, output_path, limit=limit)
    n_write = written

    size_mb = output_path.stat().st_size / (1024 * 1024)
    typer.echo(f"\nDone. Wrote {written:,} rows ({size_mb:.1f} MB) to:\n  {output_path}")
    typer.echo(
        "\nNext steps:\n"
        "  Inspect raw samples  : python scripts/inspect_xlam.py\n"
        "  Enable for training  : copy the file to data/train/raw/ then make preprocess"
    )


def _get_hf_token() -> str | None:
    """Read HF token from env (.env) or huggingface-cli login cache."""
    for key in ("HUGGINGFACE_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    try:
        from huggingface_hub import get_token  # type: ignore[import]

        return get_token()
    except ImportError:
        return None


def _apply_hf_token(token: str) -> None:
    """Ensure huggingface_hub / datasets see the same token."""
    os.environ["HUGGINGFACE_TOKEN"] = token
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token


def _verify_hub_login(token: str) -> str:
    try:
        from huggingface_hub import HfApi  # type: ignore[import]
    except ImportError as e:
        typer.echo(
            "ERROR: install huggingface-hub: pip install -r requirements-xlam.txt",
            err=True,
        )
        raise typer.Exit(code=1) from e

    try:
        info = HfApi(token=token).whoami()
        return str(info.get("name") or info.get("fullname") or "unknown")
    except Exception as e:
        typer.echo(
            "ERROR: HuggingFace token is invalid or expired.\n"
            "  Create a new token: https://huggingface.co/settings/tokens\n"
            "  Update HUGGINGFACE_TOKEN in .env",
            err=True,
        )
        raise typer.Exit(code=1) from e


def _verify_dataset_access(token: str) -> None:
    """Probe the gated data file (README alone is not enough)."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
        from huggingface_hub.errors import GatedRepoError  # type: ignore[import]
    except ImportError as e:
        typer.echo(
            "ERROR: install huggingface-hub: pip install -r requirements-xlam.txt",
            err=True,
        )
        raise typer.Exit(code=1) from e

    try:
        hf_hub_download(
            repo_id=HF_DATASET,
            filename=HF_DATA_FILE,
            repo_type="dataset",
            token=token,
        )
        typer.echo("Dataset access OK.")
    except GatedRepoError:
        typer.echo(
            "ERROR: token is set, but your HuggingFace account is NOT authorized "
            "for this dataset yet.\n"
            f"  1. Open (logged in as the same user as your token): {_GATED_DATASET_URL}\n"
            "  2. Click 'Agree and access repository' / 'Request access'\n"
            "  3. Wait for approval if the page says access is pending\n"
            "  4. Re-run: .\\scripts\\download_xlam.ps1\n"
            "\n"
            "Note: a valid token alone is not enough; you must be on the dataset's "
            "authorized list.",
            err=True,
        )
        raise typer.Exit(code=1)
    except Exception as e:
        if _is_gated_or_auth_error(e):
            typer.echo(
                "ERROR: token is set, but your HuggingFace account is NOT authorized "
                "for this dataset yet.\n"
                f"  1. Open (logged in as the same user as your token): {_GATED_DATASET_URL}\n"
                "  2. Click 'Agree and access repository' / 'Request access'\n"
                "  3. Wait for approval if the page says access is pending\n"
                "  4. Re-run: .\\scripts\\download_xlam.ps1",
                err=True,
            )
            raise typer.Exit(code=1) from e
        typer.echo(f"ERROR: dataset access check failed: {e}", err=True)
        raise typer.Exit(code=1) from e


def _download_hub_json(token: str) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore[import]

    path_str = hf_hub_download(
        repo_id=HF_DATASET,
        filename=HF_DATA_FILE,
        repo_type="dataset",
        token=token,
    )
    return Path(path_str)


def _export_json_to_jsonl(cached_json: Path, output_path: Path, limit: int) -> int:
    """Convert Hub JSON array file to one-json-object-per-line JSONL."""
    typer.echo(f"Reading {cached_json} ...")
    with cached_json.open(encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise typer.BadParameter(
            f"Expected a JSON array in {HF_DATA_FILE}, got {type(data).__name__}"
        )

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
            if written % 5000 == 0 or written == n_write:
                pct = written / n_write * 100
                typer.echo(f"  {written:>6,} / {n_write:,}  ({pct:.1f}%)")
    return written


def _is_gated_or_auth_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "gated" in msg
        or "authenticated" in msg
        or "authorized list" in msg
        or "401" in msg
        or "403" in msg
    )


def _resolve_output_path(config_path: str, cli_out: Path | None) -> Path:
    """Prefer CLI --out, then config xlam.raw_cache, then the default constant."""
    if cli_out is not None:
        return cli_out.resolve() if not cli_out.is_absolute() else cli_out

    # Try to read from config without crashing if config is missing
    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from toolcall_lm.utils.config import load_config, resolve_path  # noqa: PLC0415

        cfg = load_config(config_path)
        raw_cache = getattr(getattr(cfg, "xlam", None), "raw_cache", None)
        if raw_cache:
            return resolve_path(raw_cache)
    except Exception:
        pass

    return DEFAULT_OUT


if __name__ == "__main__":
    sys.exit(app())
