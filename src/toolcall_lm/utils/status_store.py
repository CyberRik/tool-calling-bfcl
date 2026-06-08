"""Runtime training status store.

Maintains a single JSON file at a configurable path (default: runtime/status.json)
that is updated by StatusCallback during training and read by TelegramStatusBot
to answer /status and /health queries.

All writes are atomic (temp file + os.replace) via the existing write_json_atomic
helper so concurrent readers never see a partial write.

Schema
------
{
  "run_name":              str,
  "state":                 "initializing" | "training" | "complete" | "failed",
  "global_step":           int,
  "latest_loss":           float | null,
  "start_time":            ISO-8601 UTC string,
  "uptime_seconds":        float,
  "last_checkpoint":       str | null,   # e.g. "checkpoint-3000"
  "last_heartbeat":        ISO-8601 UTC string,
  "hostname":              str,
  "watchdog_active":       bool,
  "notifications_enabled": bool,
  "gpu_memory_used_gb":    float | null,
  "gpu_memory_total_gb":   float | null
}
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .io import write_json_atomic
from .logging import get_logger

log = get_logger(__name__)


class StatusStore:
    """Read/write the runtime status JSON file.

    Parameters
    ----------
    path:
        Absolute path to the status file (e.g. REPO_ROOT/runtime/status.json).
        The parent directory is created on first write.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def update(self, **fields: Any) -> None:
        """Merge fields into the current status and write atomically.

        Reads the existing file first so partial updates don't lose previous
        fields.  Auto-stamps ``updated_at`` with the current UTC time unless
        the caller explicitly provides an ``updated_at`` value (useful in tests
        to simulate stale or offline states).
        """
        current = self.read()
        current.update({k: v for k, v in fields.items() if v is not None or k in fields})
        if "updated_at" not in fields:
            current["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            write_json_atomic(self._path, current)
        except Exception as exc:
            log.warning("[StatusStore] Write failed: %s", exc)

    def read(self) -> dict:
        """Return the current status dict, or {} if the file does not exist."""
        if not self._path.exists():
            return {}
        try:
            import json
            with open(self._path, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            log.warning("[StatusStore] Read failed: %s", exc)
            return {}


def query_gpu_memory() -> tuple[float | None, float | None]:
    """Return (used_gb, total_gb) from the first CUDA device, or (None, None)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None, None
        used = torch.cuda.memory_reserved(0) / 1e9
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 1e9
        return round(used, 2), round(total, 2)
    except Exception:
        return None, None
