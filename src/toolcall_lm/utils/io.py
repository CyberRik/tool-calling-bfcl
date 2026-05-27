"""JSONL read/write + atomic JSON dump.

JSONL is the lingua franca for chat datasets — one example per line, easy
to inspect with `head` and `wc -l`. These helpers tolerate trailing newlines
and skip blank lines so partial uploads don't crash the loader.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield each JSON object from a .jsonl file. Skips blank lines."""
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Malformed JSON on line {i} of {path}: {e.msg}"
                ) from e


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows to a .jsonl file. Returns the number of rows written.

    The parent directory is created if missing. This is intentional: callers
    almost always want this behavior, and forgetting it leads to confusing
    FileNotFoundError messages.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json_atomic(path: str | Path, obj: Any, indent: int = 2) -> None:
    """Write JSON atomically (via temp file + rename).

    Useful for metric / state files that callers might read concurrently.
    Half-written files are the most common source of "file is corrupted"
    bug reports in long-running training jobs.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
        suffix=".tmp",
    )
    try:
        json.dump(obj, tmp, indent=indent, ensure_ascii=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        os.replace(tmp.name, path)
    except Exception:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
        raise


def read_json(path: str | Path) -> Any:
    """Read a single JSON document."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
