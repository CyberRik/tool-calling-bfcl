"""Windows UTF-8 compatibility for third-party packages that read text without encoding.

TRL 1.4.x loads every bundled ``.jinja`` chat template at import time via
``Path.read_text()`` with no ``encoding=``. On Windows the default locale
encoding is often cp1252, which fails on UTF-8 bytes in templates such as
``deepseekv3.jinja`` (e.g. the ``→`` arrow).

This module patches ``pathlib.Path.read_text`` so ``encoding=None`` defaults to
UTF-8 on Windows only. Apply before any ``import trl`` (or import
``toolcall_lm``, which applies it automatically from ``__init__.py``).

Environment alternative (must be set before the interpreter starts):
  set PYTHONUTF8=1
  python -X utf8 ...
"""

from __future__ import annotations

import sys
from pathlib import Path

_PATCHED_ATTR = "_toolcall_lm_utf8_read_text_patched"


def apply_windows_utf8_compat() -> None:
    """Default ``Path.read_text()`` to UTF-8 on Windows when encoding is omitted."""
    if not sys.platform.startswith("win"):
        return
    if getattr(Path.read_text, _PATCHED_ATTR, False):
        return

    _original = Path.read_text

    def _read_text(
        self: Path,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> str:
        if encoding is None:
            encoding = "utf-8"
        return _original(self, encoding=encoding, errors=errors, newline=newline)

    setattr(_read_text, _PATCHED_ATTR, True)
    Path.read_text = _read_text  # type: ignore[method-assign]
