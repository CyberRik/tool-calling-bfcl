"""ToolACE trajectory analyzer.

Converts a single converted ToolACE trajectory (messages[] + tools[] already
in the unified OpenAI schema produced by ``_convert_toolace()``) into a
:class:`TrajectoryAnalysis` metadata object suitable for:

* filtering (hard criteria H1-H5, exclusions E1-E5)
* curriculum ordering (TUS score, curriculum_tier)
* BFCL contamination checks (bfcl_overlap_risk)
* ablation dataset construction (subset_type flags)
* group-aware train/val splitting (metadata fields)

Main entry point::

    from toolcall_lm.data.toolace.analyzer import analyze_trajectory
    analysis = analyze_trajectory(messages, tools)

This module operates entirely on Python dicts — no tokenizer, no model.
Token counts use the standard ``chars / 4`` BPE approximation.

Metrics implemented
-------------------
RID  Reinjection Density:  n_reinjection_cycles / n_tool_result_turns
ESD  Effective Supervision Density:  asst_chars_after_tool / total_asst_chars
SPS  State Persistence Score:  n_distinct * RID * (1 + state_reuse) / n_tools
CPI  Context Pressure Index:  RID * log2(1 + tokens/512) * (1 + long_ctx)
TUS  Trajectory Utility Score:  weighted composite in [0, 1]

Hard criteria (ALL must pass)
------------------------------
H1  n_tool_result_turns >= 1
H2  trajectory_depth >= 4
H3  has_assistant_continuation == True
H4  no parse error (caller's responsibility; flagged as E3 externally)
H5  n_distinct_tools_called >= 1

Hard exclusions (ANY triggers removal)
----------------------------------------
E1  trajectory_depth <= 2
E2  n_tool_result_turns == 0
E3  parse error from _convert_toolace() (detected externally)
E4  every assistant turn is FC-only with zero NL content
E5  tool results never followed by an assistant continuation
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

# Characters-per-token approximation (standard BPE baseline for preprocessing).
CHARS_PER_TOKEN: int = 4

# Token threshold above which a trajectory is classified as long-context.
LONG_CONTEXT_TOKEN_THRESHOLD: int = 4096

# -------------------------------------------------------------------------
# Domain-keyword sets for BFCL overlap risk detection
# -------------------------------------------------------------------------

_BFCL_DOMAIN_KEYWORDS: frozenset[str] = frozenset({
    # financial
    "stock", "portfolio", "fund", "equity", "market", "invest", "bond",
    "dividend", "earning", "forex", "crypto", "trade",
    # sports
    "score", "player", "team", "match", "game", "tournament", "league",
    "athlete", "season", "standings",
    # food / restaurant
    "restaurant", "menu", "recipe", "cuisine", "dish", "ingredient", "cook",
    # location / maps
    "location", "map", "coordinate", "direction", "distance", "navigate",
    "address", "latitude", "longitude", "route",
    # weather
    "weather", "temperature", "forecast", "humidity", "precipitation",
    # calendar / scheduling
    "calendar", "schedule", "appointment", "event", "meeting", "deadline",
    "reminder",
})

# Markers that suggest a clarification question in an assistant NL turn.
#
# Two-path detection (both checked in detect_clarification_flow):
#   Path 1 — explicit phrase markers (high precision, lower recall)
#   Path 2 — structural interrogative check: turn starts with a question word
#             AND ends with "?" AND is at least 20 chars (catches natural
#             "Which X and how many Y?" patterns without re-introducing the
#             bare "which " false-positive from ordinary NL turns)
#
# Deliberately excludes bare "?" and single common words that trigger on
# greetings, rhetorical acknowledgements, and ordinary follow-up turns.
_CLARIFICATION_MARKERS: tuple[str, ...] = (
    "please clarify",
    "please specify",
    "could you clarify",
    "could you specify",
    "could you tell me which",
    "could you tell me what",
    "could you elaborate",
    "can you specify",
    "can you clarify",
    "what do you mean",
    "what exactly do you",
    "which specific",
    "which one do you",
    "did you mean",
    "need you to specify",
    "need more details about",
    "need more information about",
    "unclear what you",
    "unclear which",
    "missing information",
    "more details about which",
)

# Interrogative starters for the structural clarification check (Path 2).
_CLARIFICATION_INTERROGATIVE_STARTERS: tuple[str, ...] = (
    "which ",
    "what ",
    "how ",
    "where ",
    "when ",
    "who ",
    "whose ",
    "whom ",
)


def _is_interrogative_clarification(content: str) -> bool:
    """Structural check: does this turn ask a genuine missing-information question?

    Returns True when the assistant turn:
      1. Starts with an interrogative word ("which", "what", "how", ...)
      2. Ends with "?"
      3. Is at least 20 characters long (filters short rhetorical tags)

    This catches natural patterns like "Which restaurant and for how many people?"
    while avoiding false positives from greetings ("Hello?") and short rhetorical
    affirmations ("Okay, ready?").
    """
    stripped = content.strip()
    if len(stripped) < 20 or not stripped.endswith("?"):
        return False
    lower = stripped.lower()
    return any(lower.startswith(s) for s in _CLARIFICATION_INTERROGATIVE_STARTERS)

# Strings that suggest an error / empty tool result.
_ERROR_MARKERS: tuple[str, ...] = (
    "error",
    "failed",
    "not found",
    "exception",
    "invalid",
    "denied",
    "forbidden",
    "timeout",
    "unavailable",
    "does not exist",
    "no such",
    "unsuccessful",
)

# Strings that suggest a mid-trajectory user constraint addition.
#
# Requirement: explicit modification semantics — NOT generic follow-up
# conversation. Excludes common words ("but ", "also ", "only ", "don't")
# that appear in ordinary follow-up turns and cause high false-positive rates.
_CONSTRAINT_MARKERS: tuple[str, ...] = (
    "actually,",
    "actually i want",
    "actually i need",
    "actually i meant",
    "wait, ",
    "changed my mind",
    "on second thought",
    "instead of that",
    "instead, ",
    "cancel that",
    "forget that",
    "scratch that",
    "disregard",
    "no, instead",
    "rather than that",
)


# -------------------------------------------------------------------------
# TrajectoryAnalysis dataclass
# -------------------------------------------------------------------------

@dataclass
class TrajectoryAnalysis:
    """Structural metadata for one converted ToolACE trajectory.

    All fields use simple Python types so ``dataclasses.asdict()`` produces
    a plain JSON-serializable dict.

    Usage::

        analysis = analyze_trajectory(messages, tools)
        row_dict = dataclasses.asdict(analysis)   # ready for JSONL write
    """

    # --- Structural ---
    trajectory_depth: int = 0
    """Total number of message turns (all roles)."""

    n_tool_calls: int = 0
    """Total FC invocations across all assistant turns."""

    n_tool_result_turns: int = 0
    """Count of ``role == 'tool'`` turns."""

    n_reinjection_cycles: int = 0
    """Count of consecutive (tool → assistant) pairs."""

    n_distinct_tools_called: int = 0
    """Unique tool function names invoked."""

    n_tools_available: int = 0
    """Length of the tools[] list (decision complexity denominator)."""

    # --- Behavioral flags ---
    has_tool_result: bool = False
    has_assistant_continuation: bool = False
    """True if any assistant turn immediately follows a tool turn."""

    has_chained_call: bool = False
    """True if any FC argument value derives from the preceding tool result."""

    has_parallel_calls: bool = False
    """True if any assistant turn issues more than one simultaneous FC."""

    has_clarification: bool = False
    """True if an assistant NL turn asks for clarification before the first FC."""

    has_error_recovery: bool = False
    """True if an error/empty tool result is followed by a recovery FC."""

    has_state_reuse: bool = False
    """True if the same argument value appears in 2+ FC across different turns."""

    has_delayed_constraint: bool = False
    """True if a user turn after the first FC adds a new constraint."""

    has_long_context: bool = False
    """True if estimated_tokens > 4096."""

    # --- Density metrics ---
    reinjection_density: float = 0.0
    """n_reinjection_cycles / n_tool_result_turns  (RID, range [0, 1])."""

    continuation_density: float = 0.0
    """asst_turns_after_tool / total_asst_turns  (turn-count ratio)."""

    esd: float = 0.0
    """Effective Supervision Density: asst_chars_after_tool / total_asst_chars."""

    # --- Size ---
    estimated_tokens: int = 0
    """Total sequence length estimate: (message_chars + tool_schema_chars) / 4."""

    context_pressure: str = "low"
    """'low' (<= 1024 tok), 'medium' (<= 4096), 'high' (> 4096)."""

    asst_fraction: float = 0.0
    """total_asst_chars / grand_total_chars  (trainable-token fraction estimate)."""

    # --- Composite scores ---
    trajectory_utility_score: float = 0.0
    """TUS after soft-exclusion penalties, capped to [0, 1]."""

    tus_soft_penalty: float = 1.0
    """Multiplier from soft-exclusion rules S1-S3 (applied before capping)."""

    sps: float = 0.0
    """State Persistence Score: n_distinct * RID * (1+state_reuse) / n_tools."""

    cpi: float = 0.0
    """Context Pressure Index: RID * log2(1+tokens/512) * (1+long_ctx)."""

    # --- Classification ---
    subset_type: str = "single_turn_fc"
    """One of the subset_type taxonomy values (§4.1 of the spec)."""

    curriculum_tier: int = 0
    """1-4 for usable trajectories; 0 if hard criteria fail."""

    # --- Quality gates ---
    hard_criteria_passed: bool = False
    """True if H1-H5 all pass and no E1-E5 exclusion fires."""

    exclusion_reasons: list[str] = field(default_factory=list)
    """Human-readable list of failed criteria codes."""

    # --- Risk flags ---
    bfcl_overlap_risk: bool = False
    """True if tool names / content match known BFCL domain keywords."""

    is_templated_continuation: bool = False
    """Requires dataset-level cosine similarity pass; always False here."""

    # --- Percentile (filled post-hoc by the analysis script) ---
    tus_percentile: int = 0
    """Rank within the hard-criteria-passing subset, 0-100."""


# -------------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------------

def _msg_text(msg: dict) -> str:
    """Return all text content from a message for length estimation."""
    parts: list[str] = []
    content = msg.get("content")
    if content:
        parts.append(str(content))
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        args = fn.get("arguments") or ""
        if name:
            parts.append(name)
        if args:
            parts.append(str(args))
    return " ".join(parts)


def _parse_args(raw: Any) -> dict:
    """Parse tool-call arguments to a dict; return {} on failure."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, ValueError):
            return {}
    return {}


def _extract_leaf_values(obj: Any, min_len: int = 4, _depth: int = 0) -> set[str]:
    """Recursively collect scalar values from a JSON object.

    Only strings/numbers with at least ``min_len`` characters are returned
    so that common single-char or trivially short tokens don't pollute the
    chained-call detection.
    """
    values: set[str] = set()
    if _depth > 6:
        return values
    if isinstance(obj, (str, int, float, bool)):
        v = str(obj).strip()
        if len(v) >= min_len:
            values.add(v)
    elif isinstance(obj, list):
        for item in obj:
            values |= _extract_leaf_values(item, min_len, _depth + 1)
    elif isinstance(obj, dict):
        for val in obj.values():
            values |= _extract_leaf_values(val, min_len, _depth + 1)
    return values


def _parse_tool_result(content: str) -> Any:
    """Parse a tool result turn content string; return None on failure."""
    if not content:
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return None


def _is_error_result(content: str) -> bool:
    """Return True if a tool result looks like an error or empty response."""
    if not content:
        return True
    stripped = content.strip()
    # Structurally empty
    if stripped in ("[]", "{}", "null", "None", '""', "''", ""):
        return True
    # Parse and inspect
    parsed = _parse_tool_result(content)
    if parsed is not None:
        if isinstance(parsed, list) and len(parsed) == 0:
            return True
        if isinstance(parsed, dict) and len(parsed) == 0:
            return True
        if isinstance(parsed, bool):
            # A bare boolean is often a trivial acknowledgement, not an error,
            # but a False result can indicate failure.
            return parsed is False
    # Keyword heuristic
    content_lower = content.lower()
    return any(m in content_lower for m in _ERROR_MARKERS)


# -------------------------------------------------------------------------
# Public pattern-detection helpers
# -------------------------------------------------------------------------

def detect_clarification_flow(messages: list[dict]) -> bool:
    """Return True if an assistant NL turn before the first FC asks for clarification.

    Pattern D from the spec: [user] → [assistant_clarification] → [user_answer]
    → [assistant_FC] → ...
    """
    first_fc_idx: int | None = None
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            first_fc_idx = i
            break

    if first_fc_idx is None:
        return False

    for m in messages[:first_fc_idx]:
        if m.get("role") != "assistant":
            continue
        if m.get("tool_calls"):
            continue  # not a pure NL turn
        raw_content = m.get("content") or ""
        content_lower = raw_content.lower()
        # Path 1: explicit phrase markers
        if any(marker in content_lower for marker in _CLARIFICATION_MARKERS):
            return True
        # Path 2: structural interrogative — starts with question word, ends with "?"
        if _is_interrogative_clarification(raw_content):
            return True
    return False


def detect_state_reuse(messages: list[dict]) -> bool:
    """Return True if the same argument value appears in 2+ FC from different turns.

    Extracts leaf values from each assistant turn's tool_call arguments,
    then checks whether any value is shared across at least two distinct turns.
    """
    turn_value_sets: list[set[str]] = []
    for m in messages:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        vals: set[str] = set()
        for tc in m.get("tool_calls") or []:
            args = _parse_args((tc.get("function") or {}).get("arguments", "{}"))
            vals |= _extract_leaf_values(args, min_len=3)
        if vals:
            turn_value_sets.append(vals)

    if len(turn_value_sets) < 2:
        return False

    # Any value appearing in 2+ distinct assistant FC turns
    seen: dict[str, int] = {}  # value -> first turn index
    for turn_idx, vals in enumerate(turn_value_sets):
        for v in vals:
            if v in seen and seen[v] != turn_idx:
                return True
            seen.setdefault(v, turn_idx)
    return False


def detect_chained_call(messages: list[dict]) -> bool:
    """Return True if any FC arguments contain values derived from the preceding tool result.

    A value is considered "derived" if it:

    1. Appears in the immediately preceding tool result.
    2. Does NOT appear in any prior user message (to avoid false-positives
       where the user already supplied the value).

    Minimum value length is 4 characters to exclude trivial tokens.
    """
    # Collect all values from all user messages up-front.
    user_supplied: set[str] = set()
    for m in messages:
        if m.get("role") == "user":
            content = (m.get("content") or "").split()
            user_supplied.update(
                w.strip(".,!?\"'()[]{}") for w in content if len(w) >= 4
            )

    pending_result_values: set[str] = set()

    for m in messages:
        role = m.get("role")

        if role == "tool":
            parsed = _parse_tool_result(m.get("content") or "")
            if parsed is not None:
                raw_vals = _extract_leaf_values(parsed, min_len=4)
                # Only keep values NOT in the user's prior input
                pending_result_values = raw_vals - user_supplied
            else:
                pending_result_values = set()

        elif role == "assistant" and m.get("tool_calls"):
            if pending_result_values:
                for tc in m.get("tool_calls") or []:
                    args = _parse_args((tc.get("function") or {}).get("arguments", "{}"))
                    arg_vals = _extract_leaf_values(args, min_len=4)
                    if pending_result_values & arg_vals:
                        return True
            # After seeing an assistant turn, reset pending result values;
            # the chain must be direct (tool → immediate next FC).
            pending_result_values = set()

        elif role == "user":
            # User intervention resets the chain.
            pending_result_values = set()

    return False


def detect_error_recovery(messages: list[dict]) -> bool:
    """Return True if an error/empty tool result is directly followed by a recovery FC.

    Recovery means the assistant responds to the bad result with a new tool call
    (different arguments or tool name) rather than an NL apology or silence.
    """
    for i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        if not _is_error_result(m.get("content") or ""):
            continue
        # Look at the very next assistant turn
        for j in range(i + 1, len(messages)):
            nxt = messages[j]
            if nxt.get("role") == "assistant":
                if nxt.get("tool_calls"):
                    return True
                break  # NL response, not automatic recovery
            if nxt.get("role") == "user":
                break  # user intervened
    return False


def detect_delayed_constraint(messages: list[dict]) -> bool:
    """Return True if a user turn after the first FC adds a new constraint."""
    first_fc_idx: int | None = None
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            first_fc_idx = i
            break
    if first_fc_idx is None:
        return False

    for m in messages[first_fc_idx + 1:]:
        if m.get("role") != "user":
            continue
        content = (m.get("content") or "").lower()
        if any(marker in content for marker in _CONSTRAINT_MARKERS):
            return True
    return False


# -------------------------------------------------------------------------
# Scoring helpers
# -------------------------------------------------------------------------

def compute_tus(
    reinjection_density: float,
    n_reinjection_cycles: int,
    has_chained_call: bool,
    has_state_reuse: bool,
    has_error_recovery: bool,
    has_clarification: bool,
    estimated_tokens: int,
) -> float:
    """Compute the raw Trajectory Utility Score (before soft penalties).

    Formula (spec §5.5):

        TUS = 0.35 * RID
            + 0.20 * min(1, cycles / 4)
            + 0.18 * chained
            + 0.10 * state_reuse
            + 0.07 * error_recovery
            + 0.05 * clarification
            + 0.05 * log2(1 + tokens / 2048)

    Returns a float in [0, 1] (capped).
    """
    score = (
        0.35 * reinjection_density
        + 0.20 * min(1.0, n_reinjection_cycles / 4.0)
        + 0.18 * float(has_chained_call)
        + 0.10 * float(has_state_reuse)
        + 0.07 * float(has_error_recovery)
        + 0.05 * float(has_clarification)
        + 0.05 * math.log2(1.0 + estimated_tokens / 2048.0)
    )
    return min(1.0, max(0.0, score))


def _compute_soft_penalty(
    n_reinjection_cycles: int,
    trajectory_depth: int,
    messages: list[dict],
) -> float:
    """Return a TUS multiplier from soft exclusion rules S1-S3 (range (0, 1])."""
    penalty = 1.0

    # S1: single cycle AND shallow trajectory
    if n_reinjection_cycles == 1 and trajectory_depth <= 4:
        penalty *= 0.6

    # S2: >50% of turns are NL exchanges with no FC adjacency
    total = len(messages)
    if total > 0:
        # Build the set of indices that are adjacent to an FC turn
        fc_adjacent: set[int] = set()
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                if i > 0:
                    fc_adjacent.add(i - 1)
                fc_adjacent.add(i)
                if i < total - 1:
                    fc_adjacent.add(i + 1)
        nl_non_fc = sum(
            1
            for i, m in enumerate(messages)
            if m.get("role") in ("user", "assistant")
            and not m.get("tool_calls")
            and i not in fc_adjacent
        )
        if nl_non_fc / total > 0.50:
            penalty *= 0.7

    # S3: all tool results are trivially minimal
    tool_results = [m for m in messages if m.get("role") == "tool"]
    if tool_results:
        def _is_trivial(m: dict) -> bool:
            content = (m.get("content") or "").strip()
            if len(content) < 10:
                return True
            try:
                p = json.loads(content)
                return isinstance(p, bool) or (
                    isinstance(p, (list, dict)) and len(p) <= 1
                ) or (isinstance(p, str) and len(p) < 20)
            except (json.JSONDecodeError, ValueError):
                return False

        if all(_is_trivial(m) for m in tool_results):
            penalty *= 0.8

    return penalty


def _classify_subset_type(
    n_reinjection_cycles: int,
    has_tool_result: bool,
    has_assistant_continuation: bool,
    has_chained_call: bool,
    has_state_reuse: bool,
    has_clarification: bool,
    has_error_recovery: bool,
    has_parallel_calls: bool,
    has_long_context: bool,
    reinjection_density: float,
) -> str:
    """Priority-ordered subset type assignment (spec §4.1)."""
    if not has_tool_result or not has_assistant_continuation:
        return "single_turn_fc"
    # Priority from most specific / highest-value to least
    if has_long_context and reinjection_density >= 0.5:
        return "long_context_pressure"
    if has_error_recovery:
        return "error_recovery"
    if has_clarification:
        return "clarification_flow"
    if has_state_reuse and n_reinjection_cycles >= 2:
        return "state_persistence"
    if has_chained_call:
        return "chained_dependency"
    if has_parallel_calls:
        return "parallel_integration"
    if n_reinjection_cycles >= 2:
        return "reinjection_chain"
    if n_reinjection_cycles == 1:
        return "basic_reinjection"
    return "single_turn_fc"


def _classify_curriculum_tier(tus: float, subset_type: str) -> int:
    """Map TUS + subset_type to tier 1-4; 0 is assigned externally for fails."""
    if subset_type == "single_turn_fc":
        return 0
    if tus > 0.75 or subset_type == "long_context_pressure":
        return 4
    if tus > 0.60 or subset_type in (
        "state_persistence", "error_recovery", "clarification_flow"
    ):
        return 3
    if tus > 0.40 or subset_type in (
        "reinjection_chain", "chained_dependency", "parallel_integration"
    ):
        return 2
    return 1


def _classify_context_pressure(estimated_tokens: int) -> str:
    if estimated_tokens > 4096:
        return "high"
    if estimated_tokens > 1024:
        return "medium"
    return "low"


def _has_bfcl_overlap(tools: list[dict], messages: list[dict]) -> bool:
    """Return True if tool names / descriptions / user content match BFCL domains."""
    for t in tools:
        fn = t.get("function") or {}
        text = (fn.get("name") or "").lower() + " " + (fn.get("description") or "").lower()
        if any(kw in text for kw in _BFCL_DOMAIN_KEYWORDS):
            return True
    for m in messages:
        if m.get("role") == "user":
            content = (m.get("content") or "").lower()
            if any(kw in content for kw in _BFCL_DOMAIN_KEYWORDS):
                return True
    return False


# -------------------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------------------

def analyze_trajectory(
    messages: list[dict],
    tools: list[dict],
) -> TrajectoryAnalysis:
    """Analyze a single converted ToolACE trajectory.

    Parameters
    ----------
    messages:
        OpenAI-schema message list from ``_convert_toolace()`` output.
        Roles: "system", "user", "assistant", "tool".
    tools:
        Tool spec list from ``_convert_toolace()`` output.

    Returns
    -------
    TrajectoryAnalysis
        Fully populated metadata object. Does not modify inputs.

    Notes
    -----
    Hard criterion H4 (no parse error) cannot be checked here — the caller
    is responsible for catching ``ValueError`` from ``_convert_toolace()``
    and recording ``exclusion_reason = "E3: parse error"``.
    """
    result = TrajectoryAnalysis()
    exclusion_reasons: list[str] = []

    # ------------------------------------------------------------------ #
    # 1. Structural counts
    # ------------------------------------------------------------------ #
    result.trajectory_depth = len(messages)
    result.n_tools_available = len(tools)

    role_counts: dict[str, int] = {}
    for m in messages:
        r = m.get("role") or ""
        role_counts[r] = role_counts.get(r, 0) + 1

    result.n_tool_result_turns = role_counts.get("tool", 0)
    result.has_tool_result = result.n_tool_result_turns > 0

    # Count tool calls and distinct tools
    distinct_tool_names: set[str] = set()
    for m in messages:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        result.n_tool_calls += len(tcs)
        if len(tcs) > 1:
            result.has_parallel_calls = True
        for tc in tcs:
            name = (tc.get("function") or {}).get("name") or ""
            if name:
                distinct_tool_names.add(name)
    result.n_distinct_tools_called = len(distinct_tool_names)

    # ------------------------------------------------------------------ #
    # 2. Reinjection cycles and continuation metrics
    # ------------------------------------------------------------------ #
    n_asst_turns = 0
    n_asst_after_tool = 0
    total_asst_chars = 0
    asst_after_tool_chars = 0

    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        n_asst_turns += 1
        text = _msg_text(m)
        total_asst_chars += len(text)

        prev_role = messages[i - 1].get("role") if i > 0 else None
        if prev_role == "tool":
            n_asst_after_tool += 1
            result.n_reinjection_cycles += 1
            asst_after_tool_chars += len(text)

    result.has_assistant_continuation = n_asst_after_tool > 0

    result.reinjection_density = (
        result.n_reinjection_cycles / result.n_tool_result_turns
        if result.n_tool_result_turns > 0
        else 0.0
    )
    result.continuation_density = (
        n_asst_after_tool / n_asst_turns if n_asst_turns > 0 else 0.0
    )
    result.esd = (
        asst_after_tool_chars / total_asst_chars
        if total_asst_chars > 0
        else 0.0
    )

    # ------------------------------------------------------------------ #
    # 3. Token estimates
    # ------------------------------------------------------------------ #
    total_msg_chars = sum(len(_msg_text(m)) for m in messages)
    tools_chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    grand_total_chars = total_msg_chars + tools_chars

    result.estimated_tokens = max(0, grand_total_chars // CHARS_PER_TOKEN)
    result.has_long_context = result.estimated_tokens > LONG_CONTEXT_TOKEN_THRESHOLD
    result.context_pressure = _classify_context_pressure(result.estimated_tokens)
    result.asst_fraction = (
        total_asst_chars / grand_total_chars if grand_total_chars > 0 else 0.0
    )

    # ------------------------------------------------------------------ #
    # 4. Behavioral pattern detection
    # ------------------------------------------------------------------ #
    result.has_chained_call = detect_chained_call(messages)
    result.has_state_reuse = detect_state_reuse(messages)
    result.has_error_recovery = detect_error_recovery(messages)
    result.has_clarification = detect_clarification_flow(messages)
    result.has_delayed_constraint = detect_delayed_constraint(messages)

    # ------------------------------------------------------------------ #
    # 5. Composite scores
    # ------------------------------------------------------------------ #
    raw_tus = compute_tus(
        reinjection_density=result.reinjection_density,
        n_reinjection_cycles=result.n_reinjection_cycles,
        has_chained_call=result.has_chained_call,
        has_state_reuse=result.has_state_reuse,
        has_error_recovery=result.has_error_recovery,
        has_clarification=result.has_clarification,
        estimated_tokens=result.estimated_tokens,
    )
    result.tus_soft_penalty = _compute_soft_penalty(
        n_reinjection_cycles=result.n_reinjection_cycles,
        trajectory_depth=result.trajectory_depth,
        messages=messages,
    )
    result.trajectory_utility_score = min(1.0, max(0.0, raw_tus * result.tus_soft_penalty))

    # State Persistence Score (SPS)
    result.sps = (
        result.n_distinct_tools_called
        * result.reinjection_density
        * (1.0 + float(result.has_state_reuse))
        / max(1, result.n_tools_available)
    )

    # Context Pressure Index (CPI)
    result.cpi = (
        result.reinjection_density
        * math.log2(1.0 + result.estimated_tokens / 512.0)
        * (1.0 + float(result.has_long_context))
    )

    # ------------------------------------------------------------------ #
    # 6. Risk flags
    # ------------------------------------------------------------------ #
    result.bfcl_overlap_risk = _has_bfcl_overlap(tools, messages)

    # ------------------------------------------------------------------ #
    # 7. Hard exclusion checks (E1, E2, E4, E5; E3 is caller-side)
    # ------------------------------------------------------------------ #
    if result.trajectory_depth <= 2:
        exclusion_reasons.append("E1: trajectory_depth <= 2 — no continuation possible")
    if result.n_tool_result_turns == 0:
        exclusion_reasons.append("E2: no tool result turns — zero reinjection signal")

    # E4: every assistant turn is FC-only (tool_calls present, content absent/empty)
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]
    if asst_msgs:
        all_fc_only = all(
            bool(m.get("tool_calls")) and not m.get("content")
            for m in asst_msgs
        )
        if all_fc_only:
            exclusion_reasons.append(
                "E4: all assistant turns are FC-only with zero NL content"
            )

    # E5: tool results present but no assistant continuation
    if result.has_tool_result and not result.has_assistant_continuation:
        exclusion_reasons.append(
            "E5: tool results never followed by an assistant continuation"
        )

    # ------------------------------------------------------------------ #
    # 8. Hard criteria check (H1-H5)
    # ------------------------------------------------------------------ #
    hard_failures: list[str] = []
    if result.n_tool_result_turns < 1:
        hard_failures.append("H1: n_tool_result_turns < 1")
    if result.trajectory_depth < 4:
        hard_failures.append("H2: trajectory_depth < 4")
    if not result.has_assistant_continuation:
        hard_failures.append("H3: no assistant continuation after tool result")
    # H4 is the caller's responsibility (parse error detection)
    if result.n_distinct_tools_called < 1:
        hard_failures.append("H5: n_distinct_tools_called < 1")

    all_reasons = exclusion_reasons + hard_failures
    result.hard_criteria_passed = len(all_reasons) == 0
    result.exclusion_reasons = all_reasons

    # ------------------------------------------------------------------ #
    # 9. Classification (only meaningful if hard criteria pass)
    # ------------------------------------------------------------------ #
    result.subset_type = _classify_subset_type(
        n_reinjection_cycles=result.n_reinjection_cycles,
        has_tool_result=result.has_tool_result,
        has_assistant_continuation=result.has_assistant_continuation,
        has_chained_call=result.has_chained_call,
        has_state_reuse=result.has_state_reuse,
        has_clarification=result.has_clarification,
        has_error_recovery=result.has_error_recovery,
        has_parallel_calls=result.has_parallel_calls,
        has_long_context=result.has_long_context,
        reinjection_density=result.reinjection_density,
    )

    result.curriculum_tier = (
        _classify_curriculum_tier(result.trajectory_utility_score, result.subset_type)
        if result.hard_criteria_passed
        else 0
    )

    return result


# -------------------------------------------------------------------------
# Serialization helper
# -------------------------------------------------------------------------

def analysis_to_dict(analysis: TrajectoryAnalysis) -> dict:
    """Convert a TrajectoryAnalysis to a plain JSON-serializable dict."""
    return asdict(analysis)
