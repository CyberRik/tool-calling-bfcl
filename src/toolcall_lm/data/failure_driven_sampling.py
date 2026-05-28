"""Failure-informed sampling scaffolding (no synthesis generation yet)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_failure_analysis(path: str | Path) -> dict[str, Any]:
    """Load an existing BFCL failure-analysis artifact JSON."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_failure_modes(report: dict[str, Any]) -> dict[str, int]:
    """Aggregate failure modes from flexible report shapes.

    Supported:
    - {"by_category": {"missing_arguments": 12, ...}}
    - {"failure_modes": [{"name": "...", "count": 12}, ...]}
    - {"events": [{"category": "..."} ...]}
    """
    out: dict[str, int] = {}

    by_cat = report.get("by_category")
    if isinstance(by_cat, dict):
        for k, v in by_cat.items():
            out[str(k)] = out.get(str(k), 0) + int(v)

    modes = report.get("failure_modes")
    if isinstance(modes, list):
        for m in modes:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name") or m.get("category") or "unknown")
            count = int(m.get("count") or 0)
            out[name] = out.get(name, 0) + count

    events = report.get("events")
    if isinstance(events, list):
        for e in events:
            if not isinstance(e, dict):
                continue
            name = str(e.get("category") or e.get("failure_mode") or "unknown")
            out[name] = out.get(name, 0) + 1

    return out


def rank_failure_modes(aggregated: dict[str, int]) -> dict[str, float]:
    """Return normalized descending frequency map."""
    total = sum(max(0, int(v)) for v in aggregated.values())
    if total <= 0:
        return {}
    ranked = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
    return {k: round(v / total, 4) for k, v in ranked}


def recommend_synthesis_targets(
    ranked_modes: dict[str, float],
    *,
    total_budget: int = 500,
) -> dict[str, dict[str, Any]]:
    """Recommend synthesis targets only (no generation execution).

    Returns per-mode recommendations:
      {
        "missing_arguments": {
          "weight": 0.41,
          "recommended_samples": 205,
          "suggested_complexity_tier": 2
        },
      }
    """
    out: dict[str, dict[str, Any]] = {}
    for mode, weight in ranked_modes.items():
        if weight >= 0.30:
            tier = 2
        elif weight >= 0.15:
            tier = 3
        else:
            tier = 1
        rec = max(10, int(round(total_budget * float(weight))))
        out[mode] = {
            "weight": float(weight),
            "recommended_samples": rec,
            "suggested_complexity_tier": tier,
        }
    return out
