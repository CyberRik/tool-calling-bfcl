"""Optional Weights & Biases initialization.

We don't wire W&B into the trainer directly — TRL/HF Trainer does that
automatically when `report_to: ["wandb"]` is set in the SFT config. The
helper here exists so scripts can:

  - check whether W&B is enabled and configured
  - log eval-only or inference-only metrics that the Trainer doesn't touch

If `wandb` isn't installed, this module degrades to no-ops.
"""

from __future__ import annotations

import os
from typing import Any

from ..utils.logging import get_logger

log = get_logger(__name__)


def is_enabled() -> bool:
    """W&B is enabled iff the env says we should use it and the package imports."""
    if os.environ.get("WANDB_MODE", "online").lower() == "disabled":
        return False
    try:
        import wandb  # noqa: F401
    except ImportError:
        return False
    return True


def init_run(project: str, name: str, config: dict[str, Any] | None = None,
             tags: list[str] | None = None):
    """Start a W&B run; returns the run object (or None if disabled)."""
    if not is_enabled():
        log.info("W&B disabled — skipping init")
        return None
    import wandb
    return wandb.init(project=project, name=name, config=config or {},
                      tags=tags or [], reinit=True)


def log_metrics(metrics: dict[str, Any]) -> None:
    """Log a flat dict of metrics. No-op if W&B is disabled."""
    if not is_enabled():
        return
    import wandb
    if wandb.run is not None:
        wandb.log(metrics)


def finish_run() -> None:
    if not is_enabled():
        return
    import wandb
    if wandb.run is not None:
        wandb.finish()
