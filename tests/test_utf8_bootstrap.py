"""Tests for Windows TRL UTF-8 pathlib compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from toolcall_lm.utils.utf8_bootstrap import apply_windows_utf8_compat


def test_read_text_defaults_to_utf8_on_windows(tmp_path: Path) -> None:
    """Simulate TRL's encoding=None read of a UTF-8-only file."""
    if not sys.platform.startswith("win"):
        pytest.skip("Windows-only pathlib locale default")

    path = tmp_path / "template.jinja"
    path.write_bytes(b"arrow \xe2\x86\x92 end\n")  # UTF-8 bytes for U+2192

    apply_windows_utf8_compat()
    assert path.read_text() == "arrow \u2192 end\n"


def test_bootstrap_is_idempotent() -> None:
    apply_windows_utf8_compat()
    apply_windows_utf8_compat()
