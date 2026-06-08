"""Shared utility: sample real tool specs from processed training data.

Importing live tools from the training distribution ensures synthetic
examples stay in-domain — no hardcoded GorillaFileSystem or TwitterAPI.
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def load_tool_pool(processed_path: Path, max_rows: int = 5000) -> list[dict]:
    """Read unique tool specs from a processed JSONL file.

    Deduplicates by function name so the pool contains one entry per tool
    regardless of how many training examples use it. Reads at most
    `max_rows` lines to keep startup fast on large files.
    """
    pool: list[dict] = []
    seen: set[str] = set()
    with open(processed_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for tool in row.get("tools", []):
                fn = tool.get("function", {})
                name = fn.get("name", "")
                if name and name not in seen:
                    seen.add(name)
                    pool.append(tool)
    return pool


def sample_tools(
    pool: list[dict],
    n: int,
    rng: random.Random | None = None,
) -> list[dict]:
    """Return n distinct tools from pool, using rng for reproducibility."""
    _rng = rng if rng is not None else random
    return _rng.sample(pool, min(n, len(pool)))
