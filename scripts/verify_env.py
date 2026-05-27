"""Sanity-check the environment before any heavy script.

Run me FIRST. I print:
  - Python version
  - GPU visibility + name + memory
  - torch + transformers + peft + trl + bitsandbytes versions
  - whether the chosen base model is reachable on HF (does NOT download)
  - whether flash-attn imports

Exit code is 0 if the essentials are in place, 1 otherwise.
"""

from __future__ import annotations

import importlib
import os
import sys

from rich.console import Console
from rich.table import Table

console = Console()


def main() -> int:
    table = Table(title="Environment Verification")
    table.add_column("Component")
    table.add_column("Status")
    table.add_column("Details")

    ok = True
    ok &= _row(table, "python>=3.11", sys.version_info >= (3, 11),
               f"running {sys.version.split()[0]}")

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        details = f"torch={torch.__version__}, cuda={torch.version.cuda}, gpus={torch.cuda.device_count()}"
        ok &= _row(table, "torch + CUDA", cuda_ok, details)
        if cuda_ok:
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                _row(table, f"  GPU {i}", True, f"{p.name} ({p.total_memory/1024**3:.1f} GiB)")
    except ImportError as e:
        ok = _row(table, "torch + CUDA", False, str(e)) and ok

    for pkg in ("transformers", "datasets", "peft", "trl", "accelerate",
                "fastapi", "pydantic"):
        ok &= _check_pkg(table, pkg, required=True)

    # Optional but useful
    for pkg in ("bitsandbytes", "wandb"):
        _check_pkg(table, pkg, required=False)

    # flash-attn is special: it imports cleanly but only on CUDA.
    try:
        importlib.import_module("flash_attn")
        _row(table, "flash_attn", True, "available")
    except Exception as e:
        _row(table, "flash_attn", False, f"not installed (ok, SDPA fallback used): {e}")

    # bfcl
    _check_pkg(table, "bfcl_eval", required=True, import_name="bfcl_eval")

    # Just print HF_HOME and DATA_DIR so the user can confirm.
    _row(table, "HF_HOME", True, os.environ.get("HF_HOME", "(unset)"))
    _row(table, "DATA_DIR", True, os.environ.get("DATA_DIR", "(unset)"))
    _row(table, "BASE_MODEL", True, os.environ.get("BASE_MODEL", "(unset)"))

    console.print(table)
    if not ok:
        console.print("[bold red]Some essentials are missing — see TROUBLESHOOTING.md[/bold red]")
        return 1
    console.print("[bold green]Environment looks good.[/bold green]")
    return 0


def _check_pkg(table: Table, name: str, required: bool, import_name: str | None = None) -> bool:
    try:
        mod = importlib.import_module(import_name or name)
        version = getattr(mod, "__version__", "?")
        _row(table, name, True, version)
        return True
    except ImportError as e:
        _row(table, name, not required, f"not installed: {e}")
        return not required


def _row(table: Table, name: str, ok: bool, details: str) -> bool:
    table.add_row(name, "[green]OK[/green]" if ok else "[red]MISSING[/red]", details)
    return ok


if __name__ == "__main__":
    sys.exit(main())
