"""End-to-end pipeline integrity test for ToolACE Phase 1 selection.

Tests the path:
    synthetic analyzed ToolACE rows
    → run_contamination_aware_split()  (with real-format BFCL queries)
    → export_split_jsonl()
    → build_phase1_dataset()
    → verify_phase1_toolace_integrity()

Assertions
----------
- Exact BFCL query match causes quarantine (contamination check is live)
- Tier-1 basic_reinjection rows survive into toolace_train.jsonl
- Phase 1 JSONL retains at least one reinjection cycle per ToolACE row
- verify_phase1_toolace_integrity() reports zero rows with lost reinjection
- verify_phase1_toolace_integrity() reports mean ESD above threshold
- verify_phase1_toolace_integrity() emits no warnings on clean data

This test FAILS if truncation or canonicalization destroys the continuation
supervision that caused a row to be selected in the first place.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from toolcall_lm.data.toolace.dedup import compute_trajectory_fingerprint, detect_bfcl_overlap
from toolcall_lm.data.toolace.splitter import export_split_jsonl, run_contamination_aware_split
from toolcall_lm.training.build_phase1_dataset import (
    build_phase1_dataset,
    verify_phase1_toolace_integrity,
)


# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------

def _fc(name: str, args: dict, call_id: str = "c0") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _tool_spec(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    }


def _basic_reinjection_messages(tool_name: str, result_value: str) -> list[dict]:
    """Minimal Pattern A: user → FC → tool_result → assistant_continuation."""
    return [
        {"role": "user", "content": f"Use {tool_name} to find something"},
        {"role": "assistant", "tool_calls": [_fc(tool_name, {"query": "test"}, "c0")]},
        {"role": "tool", "tool_call_id": "c0", "content": json.dumps({"result": result_value})},
        {"role": "assistant", "content": f"The result is: {result_value}"},
    ]


def _make_analyzed_row(
    tool_name: str,
    result_value: str,
    subset_type: str = "basic_reinjection",
    curriculum_tier: int = 1,
    tus: float = 0.45,
    row_hash: str = "abc123",
) -> dict:
    """Build a row in the format produced by analyze_toolace.py."""
    messages = _basic_reinjection_messages(tool_name, result_value)
    tools = [_tool_spec(tool_name)]
    return {
        "messages": messages,
        "tools": tools,
        "analysis": {
            "source_dataset": "toolace",
            "source_row_index": 0,
            "source_row_hash": row_hash,
            "converter_version": "v1.0",
            "trajectory_depth": len(messages),
            "n_tool_calls": 1,
            "n_tool_result_turns": 1,
            "n_reinjection_cycles": 1,
            "n_distinct_tools_called": 1,
            "n_tools_available": 1,
            "has_tool_result": True,
            "has_assistant_continuation": True,
            "has_chained_call": False,
            "has_parallel_calls": False,
            "has_clarification": False,
            "has_error_recovery": False,
            "has_state_reuse": False,
            "has_delayed_constraint": False,
            "has_long_context": False,
            "reinjection_density": 1.0,
            "continuation_density": 0.5,
            "esd": 0.6,
            "estimated_tokens": 120,
            "context_pressure": "low",
            "asst_fraction": 0.35,
            "trajectory_utility_score": tus,
            "tus_soft_penalty": 1.0,
            "sps": 0.5,
            "cpi": 0.2,
            "subset_type": subset_type,
            "curriculum_tier": curriculum_tier,
            "hard_criteria_passed": True,
            "exclusion_reasons": [],
            "bfcl_overlap_risk": False,
            "is_templated_continuation": False,
            "tus_percentile": 60,
        },
    }


def _make_xlam_row(tool_name: str = "search") -> dict:
    """Minimal xLAM-style single-turn row (already in unified schema)."""
    return {
        "messages": [
            {"role": "user", "content": "search for something"},
            {"role": "assistant", "tool_calls": [_fc(tool_name, {"query": "test"}, "c0")]},
        ],
        "tools": [_tool_spec(tool_name)],
        "source_dataset": "xlam",
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBfclContaminationIsLive:
    """BFCL overlap detection actually receives queries and quarantines matches."""

    def test_exact_query_match_is_quarantined(self) -> None:
        """A trajectory whose user query exactly matches a BFCL query goes to quarantine."""
        bfcl_query = "Move 'final_report.pdf' within document directory to 'temp' directory"
        bfcl_queries = [bfcl_query, "Search for recent tweets"]
        bfcl_tools = ["GorillaFileSystem", "TwitterAPI"]

        # Row 1: exact match to BFCL query — should be quarantined
        contaminated = {
            "messages": [
                {"role": "user", "content": bfcl_query},
                {"role": "assistant", "tool_calls": [_fc("GorillaFileSystem", {"path": "/tmp"}, "c0")]},
                {"role": "tool", "tool_call_id": "c0", "content": '{"ok": true}'},
                {"role": "assistant", "content": "Done."},
            ],
            "tools": [_tool_spec("GorillaFileSystem")],
            "analysis": {
                "source_row_hash": "contaminated_hash",
                "hard_criteria_passed": True,
                "curriculum_tier": 1,
                "subset_type": "basic_reinjection",
                "trajectory_utility_score": 0.45,
            },
        }

        # Row 2: clean row — should NOT be quarantined
        clean = _make_analyzed_row("get_weather", "sunny", row_hash="clean_hash")

        result = run_contamination_aware_split(
            trajectories=[contaminated, clean],
            bfcl_queries=bfcl_queries,
            bfcl_tools=bfcl_tools,
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
            seed=42,
        )

        assert len(result.quarantine) == 1, (
            f"Expected 1 quarantined row for exact BFCL query match, got {len(result.quarantine)}"
        )
        q_hash = (result.quarantine[0].get("analysis") or {}).get("source_row_hash")
        assert q_hash == "contaminated_hash", f"Wrong row quarantined: {q_hash}"

        total_split = len(result.train) + len(result.val) + len(result.test)
        assert total_split == 1, f"Expected 1 clean row in splits, got {total_split}"

    def test_empty_bfcl_queries_quarantines_nothing(self) -> None:
        """When no BFCL queries are provided, nothing is quarantined (baseline behavior)."""
        row = _make_analyzed_row("get_weather", "sunny", row_hash="h1")
        result = run_contamination_aware_split(
            trajectories=[row],
            bfcl_queries=[],
            bfcl_tools=[],
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
            seed=42,
        )
        assert len(result.quarantine) == 0
        assert len(result.train) + len(result.val) + len(result.test) == 1


class TestReinjectionSurvivesIntoPhase1:
    """Reinjection cycles survive from split through to Phase 1 JSONL."""

    def test_tier1_rows_enter_train_with_reinjection_intact(self, tmp_path: Path) -> None:
        """build_phase1_dataset() keeps Tier-1 rows and their reinjection structure."""
        # Build analyzed rows
        rows = [
            _make_analyzed_row("get_weather", "sunny", row_hash=f"h{i}", tus=0.45)
            for i in range(5)
        ]
        # One row that should be excluded (wrong tier)
        rows.append(
            _make_analyzed_row(
                "get_forecast", "cloudy",
                row_hash="h_tier2",
                subset_type="reinjection_chain",
                curriculum_tier=2,
                tus=0.55,
            )
        )

        # Run split with no BFCL contamination
        result = run_contamination_aware_split(
            trajectories=rows,
            bfcl_queries=["unrelated query that matches nothing"],
            bfcl_tools=["unrelated_tool"],
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
            seed=42,
        )
        assert len(result.quarantine) == 0, "No rows should be quarantined"

        # Export splits to disk
        split_dir = tmp_path / "splits"
        export_split_jsonl(result, split_dir)
        assert (split_dir / "toolace_train.jsonl").exists()

        # Build a minimal xLAM processed JSONL (one row)
        xlam_path = tmp_path / "xlam_processed.jsonl"
        _write_jsonl(xlam_path, [_make_xlam_row()])

        # Build Phase 1 dataset
        phase1_path = tmp_path / "phase1_train.jsonl"
        stats = build_phase1_dataset(
            xlam_processed_path=xlam_path,
            toolace_train_path=split_dir / "toolace_train.jsonl",
            output_path=phase1_path,
            seed=42,
        )

        # Verify Phase 1 was written
        assert phase1_path.exists(), "Phase 1 JSONL not created"
        phase1_rows = []
        with phase1_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    phase1_rows.append(json.loads(line))

        toolace_in_phase1 = [r for r in phase1_rows if r.get("source_dataset") == "toolace"]

        # All ToolACE rows in Phase 1 should be Tier 1 basic_reinjection
        for r in toolace_in_phase1:
            assert r.get("curriculum_tier") == 1, (
                f"Non-Tier-1 row in Phase 1: tier={r.get('curriculum_tier')}"
            )
            assert r.get("subset_type") == "basic_reinjection", (
                f"Wrong subset_type in Phase 1: {r.get('subset_type')}"
            )

        # The Tier-2 row should NOT appear in Phase 1
        for r in toolace_in_phase1:
            msgs = r.get("messages") or []
            for m in msgs:
                # The tier-2 row used "get_forecast" — should not appear
                for tc in m.get("tool_calls") or []:
                    name = (tc.get("function") or {}).get("name", "")
                    assert name != "get_forecast", "Tier-2 row leaked into Phase 1"

        # Tool calls in Phase 1 ToolACE rows should still refer to get_weather
        assert len(toolace_in_phase1) > 0, "No ToolACE rows in Phase 1 train set"

    def test_reinjection_integrity_check_passes_on_clean_phase1(self, tmp_path: Path) -> None:
        """verify_phase1_toolace_integrity() reports zero warnings on clean data."""
        rows = [
            _make_analyzed_row("get_weather", f"result_{i}", row_hash=f"h{i}")
            for i in range(4)
        ]
        result = run_contamination_aware_split(
            trajectories=rows,
            bfcl_queries=[],
            bfcl_tools=[],
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
            seed=42,
        )
        split_dir = tmp_path / "splits"
        export_split_jsonl(result, split_dir)

        xlam_path = tmp_path / "xlam.jsonl"
        _write_jsonl(xlam_path, [_make_xlam_row()])

        phase1_path = tmp_path / "phase1.jsonl"
        build_phase1_dataset(
            xlam_processed_path=xlam_path,
            toolace_train_path=split_dir / "toolace_train.jsonl",
            output_path=phase1_path,
            seed=42,
        )

        integrity = verify_phase1_toolace_integrity(phase1_path)

        assert integrity["n_toolace_rows"] > 0, "No ToolACE rows found by integrity check"
        assert integrity["pct_lost_reinjection"] == 0.0, (
            f"Reinjection cycles lost in Phase 1: "
            f"{integrity['pct_lost_reinjection']:.1f}% of rows degraded"
        )
        assert integrity["mean_esd"] >= 0.35, (
            f"Mean ESD {integrity['mean_esd']:.3f} below 0.35 threshold"
        )
        assert integrity["warnings"] == [], (
            f"Unexpected integrity warnings: {integrity['warnings']}"
        )

    def test_reinjection_integrity_check_fails_on_degraded_data(self, tmp_path: Path) -> None:
        """verify_phase1_toolace_integrity() warns when reinjection structure is missing."""
        # Manually write a Phase 1 JSONL where a ToolACE row has NO tool result
        # (simulates what would happen if truncation dropped the tool-result turn)
        degraded_row = {
            "messages": [
                {"role": "user", "content": "do something"},
                {"role": "assistant", "tool_calls": [_fc("some_tool", {"q": "v"}, "c0")]},
                # tool result turn MISSING — reinjection lost
            ],
            "tools": [_tool_spec("some_tool")],
            "source_dataset": "toolace",
            "curriculum_tier": 1,
            "subset_type": "basic_reinjection",
            "trajectory_utility_score": 0.45,
        }
        # Add clean rows to make the 10% threshold detectable
        clean_rows = [
            {
                "messages": _basic_reinjection_messages("get_weather", "sunny"),
                "tools": [_tool_spec("get_weather")],
                "source_dataset": "toolace",
                "curriculum_tier": 1,
                "subset_type": "basic_reinjection",
                "trajectory_utility_score": 0.45,
            }
            for _ in range(3)
        ]

        phase1_path = tmp_path / "degraded_phase1.jsonl"
        _write_jsonl(phase1_path, [degraded_row] + clean_rows)

        integrity = verify_phase1_toolace_integrity(phase1_path)

        assert integrity["pct_lost_reinjection"] > 0.0, (
            "Expected non-zero pct_lost_reinjection for degraded row"
        )
        assert len(integrity["warnings"]) > 0, (
            "Expected integrity warnings for degraded data"
        )

    def test_verify_ignores_xlam_rows(self, tmp_path: Path) -> None:
        """verify_phase1_toolace_integrity() skips xLAM rows (no source_dataset mismatch)."""
        # Phase 1 with only xLAM rows — integrity check should report 0 ToolACE rows
        phase1_path = tmp_path / "xlam_only.jsonl"
        _write_jsonl(phase1_path, [_make_xlam_row() for _ in range(5)])

        integrity = verify_phase1_toolace_integrity(phase1_path)
        assert integrity["n_toolace_rows"] == 0, (
            "Integrity check should find 0 ToolACE rows in an xLAM-only JSONL"
        )
        assert "No ToolACE rows found" in integrity["warnings"][0]


class TestClarificationDetectionFalsePositives:
    """Tightened clarification markers do not fire on ordinary assistant turns."""

    def _run(self, assistant_text: str) -> bool:
        from toolcall_lm.data.toolace.analyzer import detect_clarification_flow
        messages = [
            {"role": "user", "content": "help me with something"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "here is more info"},
            {"role": "assistant", "tool_calls": [_fc("tool", {"x": "y"}, "c0")]},
        ]
        return detect_clarification_flow(messages)

    def test_bare_question_mark_does_not_trigger(self) -> None:
        assert self._run("Hello! How can I help you?") is False

    def test_acknowledgement_with_question_does_not_trigger(self) -> None:
        assert self._run("Great, I can help with that. Are you ready?") is False

    def test_specific_clarification_phrase_does_trigger(self) -> None:
        assert self._run("Could you clarify which specific file you mean?") is True

    def test_what_do_you_mean_triggers(self) -> None:
        assert self._run("What do you mean by that exactly?") is True

    def test_please_clarify_triggers(self) -> None:
        assert self._run("Please clarify what you need.") is True


class TestDelayedConstraintFalsePositives:
    """Tightened constraint markers do not fire on ordinary follow-up text."""

    def _run(self, user_text: str) -> bool:
        from toolcall_lm.data.toolace.analyzer import detect_delayed_constraint
        messages = [
            {"role": "user", "content": "first request"},
            {"role": "assistant", "tool_calls": [_fc("tool", {"x": "y"}, "c0")]},
            {"role": "user", "content": user_text},
        ]
        return detect_delayed_constraint(messages)

    def test_common_but_does_not_trigger(self) -> None:
        assert self._run("But I also need the temperature in Celsius.") is False

    def test_common_also_does_not_trigger(self) -> None:
        assert self._run("Also, can you check the forecast?") is False

    def test_common_dont_does_not_trigger(self) -> None:
        assert self._run("Don't forget to include the time zone.") is False

    def test_explicit_mind_change_triggers(self) -> None:
        assert self._run("Actually, changed my mind — use Celsius instead.") is True

    def test_cancel_triggers(self) -> None:
        assert self._run("Wait, cancel that. Use the other API.") is True

    def test_on_second_thought_triggers(self) -> None:
        assert self._run("On second thought, disregard the previous request.") is True
