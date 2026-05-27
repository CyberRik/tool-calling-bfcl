"""Logging setup: rich console handler + optional file sink.

Use `get_logger(__name__)` at the top of every module. The first call sets
up the root logger; subsequent calls just return module-named children.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from rich.logging import RichHandler

_INITIALIZED = False


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
) -> None:
    """Initialize the root logger. Idempotent.

    Args:
        level: Standard logging level name.
        log_file: Optional file to also write to. Useful in training runs
            where you want a permanent record alongside the rich console.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return

    handlers: list[logging.Handler] = [
        RichHandler(rich_tracebacks=True, show_path=False, show_time=True)
    ]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # Plain formatter for the file — no rich markup, easier to grep.
        fh = logging.FileHandler(log_file)
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s | %(message)s"
            )
        )
        handlers.append(fh)

    logging.basicConfig(
        level=level.upper(),
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )

    # Quiet down chatty libraries.
    for noisy in ("transformers", "datasets", "accelerate", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    sys.excepthook = _log_uncaught
    _INITIALIZED = True


def _log_uncaught(exc_type, exc, tb) -> None:
    """Send uncaught exceptions through the logger so they hit the file too."""
    logging.getLogger("uncaught").critical(
        "Uncaught exception", exc_info=(exc_type, exc, tb)
    )


def get_logger(name: str) -> logging.Logger:
    """Return a module-named logger, initializing the root logger if needed."""
    if not _INITIALIZED:
        setup_logging()
    return logging.getLogger(name)
