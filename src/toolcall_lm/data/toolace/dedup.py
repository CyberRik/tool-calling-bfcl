"""Contamination-aware BFCL overlap and structural fingerprinting utilities.

This module is intentionally model-free and deterministic. It supports:

- BFCL overlap detection (`detect_bfcl_overlap`)
- BFCL test query loading (`load_bfcl_eval_queries`)
- Structural fingerprint construction (`compute_trajectory_fingerprint`)
- Dependency graph extraction heuristics

The output is designed to plug into split-time contamination control.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# BFCL multi-turn test file names (relative to the BFCL data directory).
_BFCL_MULTI_TURN_FILES: tuple[str, ...] = (
    "BFCL_v4_multi_turn_base.json",
    "BFCL_v4_multi_turn_miss_func.json",
    "BFCL_v4_multi_turn_miss_param.json",
    "BFCL_v4_multi_turn_long_context.json",
)


_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


_TOOL_FAMILY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "finance": (
        "stock",
        "portfolio",
        "fund",
        "equity",
        "market",
        "crypto",
        "forex",
        "price",
        "quote",
        "trade",
        "bank",
        "payment",
        "invoice",
    ),
    "sports": (
        "sport",
        "match",
        "score",
        "player",
        "team",
        "league",
        "tournament",
        "season",
        "standings",
    ),
    "food": (
        "food",
        "restaurant",
        "recipe",
        "cuisine",
        "dish",
        "ingredient",
        "menu",
        "nutrition",
    ),
    "travel": (
        "travel",
        "flight",
        "hotel",
        "booking",
        "trip",
        "itinerary",
        "airline",
    ),
    "weather": (
        "weather",
        "forecast",
        "temperature",
        "humidity",
        "precipitation",
        "wind",
        "climate",
    ),
    "maps_location": (
        "map",
        "location",
        "address",
        "coordinate",
        "route",
        "distance",
        "navigate",
        "latitude",
        "longitude",
        "geocode",
    ),
}


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _extract_user_query(messages: list[dict[str, Any]]) -> str:
    user_parts: list[str] = []
    for m in messages:
        if m.get("role") == "user":
            content = m.get("content")
            if content:
                user_parts.append(str(content))
    return " ".join(user_parts).strip()


def _tool_name(tc: dict[str, Any]) -> str:
    return str((tc.get("function") or {}).get("name") or "").strip().lower()


def _collect_called_tools(messages: list[dict[str, Any]]) -> list[str]:
    called: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            name = _tool_name(tc)
            if name:
                called.append(name)
    return called


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            return {}
    return {}


def _collect_param_key_paths(messages: list[dict[str, Any]]) -> set[str]:
    paths: set[str] = set()

    def _walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                k2 = str(k)
                p = f"{prefix}.{k2}" if prefix else k2
                paths.add(p)
                _walk(v, p)
        elif isinstance(obj, list):
            p = f"{prefix}[]" if prefix else "[]"
            paths.add(p)
            for item in obj:
                _walk(item, p)

    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            args = _parse_args((tc.get("function") or {}).get("arguments"))
            _walk(args)
    return paths


def _intent_signature(messages: list[dict[str, Any]]) -> str:
    query = _normalize_text(_extract_user_query(messages))
    # Coarse intent classes; intentionally simple and deterministic.
    keywords = {
        "lookup": ("find", "search", "lookup", "get", "show", "retrieve"),
        "book": ("book", "reserve", "schedule", "appointment"),
        "compare": ("compare", "vs", "difference", "better"),
        "navigate": ("route", "directions", "navigate", "distance"),
        "forecast": ("forecast", "predict", "tomorrow", "next week"),
        "analyze": ("analyze", "summarize", "explain", "insight"),
    }
    for label, words in keywords.items():
        if any(w in query for w in words):
            return label
    return "generic"


def _extract_tool_families_from_text(text: str) -> set[str]:
    text_n = _normalize_text(text)
    families: set[str] = set()
    for fam, kws in _TOOL_FAMILY_KEYWORDS.items():
        if any(k in text_n for k in kws):
            families.add(fam)
    return families


def _extract_tool_families(
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> set[str]:
    chunks: list[str] = []
    for t in tools:
        fn = t.get("function") or {}
        chunks.append(str(fn.get("name") or ""))
        chunks.append(str(fn.get("description") or ""))
    chunks.extend(_collect_called_tools(messages))
    chunks.append(_extract_user_query(messages))
    return _extract_tool_families_from_text(" ".join(chunks))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class OverlapResult:
    overlap_score: float
    overlap_types: list[str]
    quarantine: bool


@dataclass(frozen=True)
class TrajectoryFingerprint:
    fingerprint_id: str
    family_key: str
    role_sequence: str
    tool_sequence: tuple[str, ...]
    param_schema_signature: str
    dependency_signature: str
    subset_type: str
    reinjection_pattern: str
    tool_families: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "fingerprint_id": self.fingerprint_id,
            "family_key": self.family_key,
            "role_sequence": self.role_sequence,
            "tool_sequence": list(self.tool_sequence),
            "param_schema_signature": self.param_schema_signature,
            "dependency_signature": self.dependency_signature,
            "subset_type": self.subset_type,
            "reinjection_pattern": self.reinjection_pattern,
            "tool_families": list(self.tool_families),
        }


def _role_sequence(messages: list[dict[str, Any]]) -> str:
    return "->".join(str(m.get("role") or "?") for m in messages)


def _reinjection_pattern(messages: list[dict[str, Any]]) -> str:
    bits: list[str] = []
    for i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        next_role = messages[i + 1].get("role") if i + 1 < len(messages) else "END"
        bits.append(f"tool->{next_role}")
    return "|".join(bits) if bits else "none"


def _dependency_signature(messages: list[dict[str, Any]]) -> str:
    # Compact structural approximation:
    # each assistant tool_call turn is encoded as count + whether preceded by tool.
    parts: list[str] = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if not tcs:
            continue
        prev_tool = i > 0 and messages[i - 1].get("role") == "tool"
        parts.append(f"fc{len(tcs)}:{'dep' if prev_tool else 'init'}")
    return "|".join(parts) if parts else "none"


def _param_schema_signature(messages: list[dict[str, Any]]) -> str:
    paths = sorted(_collect_param_key_paths(messages))
    if not paths:
        return "none"
    return hashlib.sha1("|".join(paths).encode("utf-8")).hexdigest()[:16]


def compute_trajectory_fingerprint(trajectory: dict[str, Any]) -> TrajectoryFingerprint:
    """Compute a structural trajectory fingerprint (not raw-text hash only)."""
    messages = trajectory.get("messages") or []
    tools = trajectory.get("tools") or []
    analysis = trajectory.get("analysis") or {}

    role_seq = _role_sequence(messages)
    tools_seq = tuple(_collect_called_tools(messages))
    param_sig = _param_schema_signature(messages)
    dep_sig = _dependency_signature(messages)
    subset_type = str(analysis.get("subset_type") or "unknown")
    reinj = _reinjection_pattern(messages)
    tool_fams = tuple(sorted(_extract_tool_families(tools, messages)))

    family_payload = json.dumps(
        {
            "role_sequence": role_seq,
            "tool_sequence": list(tools_seq),
            "param_schema_signature": param_sig,
            "dependency_signature": dep_sig,
            "subset_type": subset_type,
            "reinjection_pattern": reinj,
            "tool_families": list(tool_fams),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    family_key = hashlib.sha1(family_payload.encode("utf-8")).hexdigest()
    fp_id = hashlib.sha256(family_payload.encode("utf-8")).hexdigest()

    return TrajectoryFingerprint(
        fingerprint_id=fp_id,
        family_key=family_key,
        role_sequence=role_seq,
        tool_sequence=tools_seq,
        param_schema_signature=param_sig,
        dependency_signature=dep_sig,
        subset_type=subset_type,
        reinjection_pattern=reinj,
        tool_families=tool_fams,
    )


def load_bfcl_eval_queries(
    bfcl_data_dir: Path | str,
) -> tuple[list[str], list[str]]:
    """Load user queries and tool names from the BFCL multi-turn test files.

    The BFCL test data lives at:
        data/bfcl/berkeley-function-call-leaderboard/data/

    Each file is JSONL with fields:
        id, question, initial_config, path, involved_classes, excluded_function

    Parameters
    ----------
    bfcl_data_dir:
        Path to the directory containing ``BFCL_v4_multi_turn_*.json`` files.

    Returns
    -------
    queries:
        Deduplicated list of user query strings extracted from the ``question``
        field (one string per user turn across all sub-conversations).
    tool_names:
        Deduplicated list of tool and class names extracted from the ``path``
        and ``involved_classes`` fields.
    """
    bfcl_data_dir = Path(bfcl_data_dir)
    queries: list[str] = []
    tool_names: list[str] = []
    seen_q: set[str] = set()
    seen_t: set[str] = set()

    for fname in _BFCL_MULTI_TURN_FILES:
        fpath = bfcl_data_dir / fname
        if not fpath.exists():
            continue
        with fpath.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                # question is a list of sub-conversations; each sub-conv is a
                # list of {role, content} turns.
                for turn_list in row.get("question") or []:
                    for turn in turn_list:
                        if turn.get("role") == "user":
                            content = (turn.get("content") or "").strip()
                            if content and content not in seen_q:
                                seen_q.add(content)
                                queries.append(content)
                # path contains function-level tool names ("GorillaFileSystem.mv")
                for p in row.get("path") or []:
                    p_str = str(p).strip()
                    if p_str and p_str not in seen_t:
                        seen_t.add(p_str)
                        tool_names.append(p_str)
                # involved_classes contains class-level names ("GorillaFileSystem")
                for cls in row.get("involved_classes") or []:
                    cls_str = str(cls).strip()
                    if cls_str and cls_str not in seen_t:
                        seen_t.add(cls_str)
                        tool_names.append(cls_str)

    return queries, tool_names


def detect_bfcl_overlap(
    trajectory: dict[str, Any],
    bfcl_queries: list[str],
    bfcl_tools: list[str],
    semantic_threshold: float = 0.72,
) -> OverlapResult:
    """Detect potential BFCL contamination overlap for one trajectory.

    Rules:
    - exact query overlap -> quarantine=True
    - high semantic overlap (> semantic_threshold) -> quarantine=True
    - otherwise risk is flagged without quarantine
    """
    messages = trajectory.get("messages") or []
    tools = trajectory.get("tools") or []

    user_query = _extract_user_query(messages)
    query_norm = _normalize_text(user_query)

    bfcl_q_exact = set(q.strip() for q in bfcl_queries if q and q.strip())
    bfcl_q_norm = set(_normalize_text(q) for q in bfcl_q_exact)
    bfcl_tool_norm = set(_normalize_text(t) for t in bfcl_tools if t)

    overlap_types: list[str] = []
    score = 0.0

    # 1. Exact query overlap
    if user_query and user_query in bfcl_q_exact:
        overlap_types.append("exact_query_overlap")
        score += 1.0

    # 2. Normalized overlap
    if query_norm and query_norm in bfcl_q_norm:
        overlap_types.append("normalized_query_overlap")
        score += 0.65

    # 3. Tool/domain overlap
    row_families = _extract_tool_families(tools, messages)
    bfcl_families = _extract_tool_families_from_text(" ".join(bfcl_tools + bfcl_queries))
    fam_jacc = _jaccard(row_families, bfcl_families)
    if fam_jacc > 0:
        overlap_types.append("tool_domain_overlap")
        score += 0.20 * fam_jacc

    # tool-name overlap
    row_tool_names = {_normalize_text(n) for n in _collect_called_tools(messages)}
    if row_tool_names and bfcl_tool_norm:
        tool_jacc = _jaccard(row_tool_names, bfcl_tool_norm)
        if tool_jacc > 0:
            overlap_types.append("tool_name_overlap")
            score += 0.25 * tool_jacc

    # 4. Semantic overlap: compare trajectory intent against each BFCL query
    # individually. A match requires both the same intent category AND tool
    # family overlap with that specific query — not against the concatenated
    # corpus (which produced a meaningless intent over all queries combined).
    intent = _intent_signature(messages)
    for bq in bfcl_queries:
        bq_intent = _intent_signature([{"role": "user", "content": bq}])
        bq_families = _extract_tool_families_from_text(bq)
        if bq_intent == intent and row_families & bq_families:
            overlap_types.append("semantic_intent_tool_family")
            score += 0.25
            break  # one matching query is sufficient

    # - same parameter structure
    row_param_paths = _collect_param_key_paths(messages)
    bfcl_param_paths = set()
    for q in bfcl_queries:
        qn = _normalize_text(q)
        # lightweight proxy: named entities often map to these parameter keys
        for key in ("city", "location", "date", "symbol", "team", "restaurant", "route"):
            if key in qn:
                bfcl_param_paths.add(key)
    param_sim = _jaccard(row_param_paths, bfcl_param_paths)
    if param_sim >= 0.40:
        overlap_types.append("semantic_param_structure")
        score += 0.20 * param_sim

    # - same API category
    if row_families & bfcl_families:
        overlap_types.append("semantic_api_category")
        score += 0.15

    quarantine = (
        "exact_query_overlap" in overlap_types
        or "normalized_query_overlap" in overlap_types
        or score >= semantic_threshold
    )

    return OverlapResult(
        overlap_score=min(1.0, round(score, 4)),
        overlap_types=sorted(set(overlap_types)),
        quarantine=quarantine,
    )
