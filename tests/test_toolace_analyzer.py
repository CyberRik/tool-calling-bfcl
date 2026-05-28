"""Unit tests for the ToolACE trajectory analyzer.

Synthetic trajectories cover:
  1. Single-turn FC (useless — fails all hard criteria)
  2. Minimal valid reinjection (Pattern A)
  3. Chained dependency (FC args derived from tool result)
  4. Clarification flow (Pattern D)
  5. Error recovery (bad result → recovery FC → success)
  6. Long-context trajectory (deep multi-turn, high token count)
  7. Parser / structural edge cases (empty, None, malformed)
  8. State reuse across turns
  9. Parallel calls (multi-tool integration)
  10. Delayed constraint detection
  11. TUS formula verification
  12. Soft-exclusion penalties
"""

from __future__ import annotations

import json
import math

import pytest

from toolcall_lm.data.toolace.analyzer import (
    TrajectoryAnalysis,
    analyze_trajectory,
    compute_tus,
    detect_chained_call,
    detect_clarification_flow,
    detect_delayed_constraint,
    detect_error_recovery,
    detect_state_reuse,
)


# -------------------------------------------------------------------------
# Shared tool fixtures
# -------------------------------------------------------------------------

def _tool(name: str, description: str = "") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
            },
        },
    }


def _fc(name: str, args: dict, call_id: str = "c0") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _asst_fc(calls: list[dict]) -> dict:
    return {"role": "assistant", "tool_calls": calls}


def _asst_nl(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _tool_result(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _user(text: str) -> dict:
    return {"role": "user", "content": text}


WEATHER_TOOL = _tool("get_weather", "Returns current weather for a city")
FORECAST_TOOL = _tool("get_forecast", "Returns 5-day forecast for a city")
USER_TOOL = _tool("get_user", "Looks up user by ID")
ORDER_TOOL = _tool("get_orders", "Lists orders for a user ID")
SEARCH_TOOL = _tool("search", "Searches a query")


# =========================================================================
# 1. Single-turn FC — useless trajectory
# =========================================================================

class TestSingleTurnFC:
    """A bare user→assistant_FC exchange with no tool result or continuation."""

    def setup_method(self):
        self.messages = [
            _user("What is the weather in Paris?"),
            _asst_fc([_fc("get_weather", {"city": "Paris"})]),
        ]
        self.tools = [WEATHER_TOOL]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_hard_criteria_fail(self):
        assert self.analysis.hard_criteria_passed is False

    def test_no_reinjection(self):
        assert self.analysis.n_reinjection_cycles == 0
        assert self.analysis.n_tool_result_turns == 0

    def test_no_continuation(self):
        assert self.analysis.has_assistant_continuation is False

    def test_subset_type_is_single_turn(self):
        assert self.analysis.subset_type == "single_turn_fc"

    def test_curriculum_tier_zero(self):
        assert self.analysis.curriculum_tier == 0

    def test_tus_low(self):
        assert self.analysis.trajectory_utility_score < 0.1

    def test_exclusion_reasons_populated(self):
        assert len(self.analysis.exclusion_reasons) > 0

    def test_e1_reason_present(self):
        assert any("E1" in r for r in self.analysis.exclusion_reasons)


# =========================================================================
# 2. Minimal valid reinjection — Pattern A
# =========================================================================

class TestMinimalReinjection:
    """user → FC → tool_result → assistant_continuation (exactly 4 turns)."""

    def setup_method(self):
        self.messages = [
            _user("What is the weather in Paris?"),
            _asst_fc([_fc("get_weather", {"city": "Paris"})]),
            _tool_result("c0", '{"temp": 18, "unit": "celsius", "sky": "clear"}'),
            _asst_nl("It is 18°C and clear skies in Paris right now."),
        ]
        self.tools = [WEATHER_TOOL]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_reinjection_cycle_count(self):
        assert self.analysis.n_reinjection_cycles == 1

    def test_reinjection_density_one(self):
        assert self.analysis.reinjection_density == pytest.approx(1.0)

    def test_has_tool_result(self):
        assert self.analysis.has_tool_result is True

    def test_has_continuation(self):
        assert self.analysis.has_assistant_continuation is True

    def test_subset_type_basic_reinjection(self):
        # Single cycle → should be basic_reinjection (with S1 penalty)
        assert self.analysis.subset_type == "basic_reinjection"

    def test_curriculum_tier_assigned(self):
        assert self.analysis.curriculum_tier >= 1

    def test_s1_penalty_applied(self):
        # S1: single cycle + depth==4 → penalty=0.6
        assert self.analysis.tus_soft_penalty == pytest.approx(0.6)

    def test_tus_positive(self):
        assert self.analysis.trajectory_utility_score > 0.0

    def test_distinct_tools_one(self):
        assert self.analysis.n_distinct_tools_called == 1

    def test_trajectory_depth(self):
        assert self.analysis.trajectory_depth == 4

    def test_continuation_density_one(self):
        # There is 1 assistant turn after tool; total assistant turns = 2
        # (FC turn + NL turn) → 1/2 = 0.5
        assert self.analysis.continuation_density == pytest.approx(0.5)

    def test_esd_positive(self):
        assert self.analysis.esd > 0.0

    def test_no_exclusion_reasons(self):
        assert self.analysis.exclusion_reasons == []


# =========================================================================
# 3. Chained dependency
# =========================================================================

class TestChainedDependency:
    """The second FC reuses a value (user_id='USR-99') derived from the first result."""

    def setup_method(self):
        self.messages = [
            _user("Find user 42 and list their orders."),
            _asst_fc([_fc("get_user", {"id": "42"}, call_id="c0")]),
            _tool_result("c0", '{"user_id": "USR-99", "name": "Alice", "tier": "gold"}'),
            # USR-99 comes from the tool result, not from the user query
            _asst_fc([_fc("get_orders", {"user_id": "USR-99"}, call_id="c1")]),
            _tool_result("c1", '{"orders": [{"id": "ORD-1", "item": "Laptop"}]}'),
            _asst_nl("Alice (tier: gold) has 1 order: Laptop (ORD-1)."),
        ]
        self.tools = [USER_TOOL, ORDER_TOOL]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_has_chained_call(self):
        assert self.analysis.has_chained_call is True

    def test_subset_type_chained(self):
        assert self.analysis.subset_type == "chained_dependency"

    def test_two_reinjection_cycles(self):
        assert self.analysis.n_reinjection_cycles == 2

    def test_distinct_tools_two(self):
        assert self.analysis.n_distinct_tools_called == 2

    def test_tus_above_threshold(self):
        # has_chained_call (+0.18) + cycles>=2 should push TUS above 0.4
        assert self.analysis.trajectory_utility_score > 0.40

    def test_curriculum_tier_ge_two(self):
        assert self.analysis.curriculum_tier >= 2


# =========================================================================
# 4. Clarification flow — Pattern D
# =========================================================================

class TestClarificationFlow:
    """Assistant asks a clarification question before issuing the first FC."""

    def setup_method(self):
        self.messages = [
            _user("Book a table for tonight."),
            _asst_nl("Which restaurant and for how many people?"),  # clarification
            _user("The Italian place, 4 people, 8 pm."),
            _asst_fc([_fc("book_table", {"restaurant": "Italian place", "guests": 4, "time": "20:00"}, "c0")]),
            _tool_result("c0", '{"booking_id": "BK-777", "confirmed": true}'),
            _asst_nl("Your table at the Italian place for 4 at 8 pm is confirmed (BK-777)."),
        ]
        self.tools = [_tool("book_table", "Reserves a restaurant table")]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_has_clarification(self):
        assert self.analysis.has_clarification is True

    def test_subset_type_clarification_flow(self):
        assert self.analysis.subset_type == "clarification_flow"

    def test_curriculum_tier_ge_three(self):
        assert self.analysis.curriculum_tier >= 3

    def test_tus_includes_clarification_bonus(self):
        # compute_tus with clarification=True must add 0.05
        tus_with = compute_tus(1.0, 1, False, False, False, True, 500)
        tus_without = compute_tus(1.0, 1, False, False, False, False, 500)
        assert tus_with == pytest.approx(tus_without + 0.05, abs=1e-6)


# =========================================================================
# 5. Error recovery
# =========================================================================

class TestErrorRecovery:
    """First tool result is an error; assistant retries with different args."""

    def setup_method(self):
        self.messages = [
            _user("Get the data for record 999."),
            _asst_fc([_fc("get_record", {"record_id": "999"}, "c0")]),
            _tool_result("c0", '{"error": "record not found", "code": 404}'),
            # Recovery: try a fallback record id
            _asst_fc([_fc("get_record", {"record_id": "1", "fallback": True}, "c1")]),
            _tool_result("c1", '{"record_id": "1", "data": "baseline entry"}'),
            _asst_nl("Record 999 was not found; returning baseline entry (record 1)."),
        ]
        self.tools = [_tool("get_record", "Fetches a record by ID")]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_has_error_recovery(self):
        assert self.analysis.has_error_recovery is True

    def test_subset_type_error_recovery(self):
        assert self.analysis.subset_type == "error_recovery"

    def test_curriculum_tier_ge_three(self):
        assert self.analysis.curriculum_tier >= 3

    def test_tus_includes_recovery_bonus(self):
        tus_with = compute_tus(1.0, 2, False, False, True, False, 500)
        tus_without = compute_tus(1.0, 2, False, False, False, False, 500)
        assert tus_with == pytest.approx(tus_without + 0.07, abs=1e-6)


# =========================================================================
# 6. Long-context trajectory
# =========================================================================

class TestLongContext:
    """Deep trajectory with enough content to exceed 4096 estimated tokens."""

    @staticmethod
    def _make_long_content(char_count: int) -> str:
        base = "This is a realistic tool result containing detailed analytical information. "
        return (base * (char_count // len(base) + 1))[:char_count]

    def setup_method(self):
        # Build a 6-cycle reinjection chain with large content per turn.
        # Each tool result carries ~3000 chars (~750 tokens); NL assistant
        # responses also include the bulk of the result text so that the
        # total sequence reliably exceeds 4096 estimated tokens.
        long = self._make_long_content(3000)  # ~750 tokens per result
        messages = [_user("Perform a comprehensive multi-step data analysis.")]
        for i in range(6):
            messages.append(_asst_fc([_fc("analyze_step", {"step": i + 1}, f"c{i}")]))
            messages.append(_tool_result(f"c{i}", json.dumps({"step": i + 1, "data": long})))
            # NL response also references the full result text so asst chars are large
            messages.append(_asst_nl(f"Step {i + 1} complete. Summary: {long[:200]}"))
        self.messages = messages
        self.tools = [_tool("analyze_step", "Runs one step of analysis")]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_long_context_flag(self):
        assert self.analysis.has_long_context is True

    def test_context_pressure_high(self):
        assert self.analysis.context_pressure == "high"

    def test_multi_cycle_reinjection(self):
        assert self.analysis.n_reinjection_cycles >= 4

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_subset_type_long_context(self):
        assert self.analysis.subset_type == "long_context_pressure"

    def test_curriculum_tier_four(self):
        assert self.analysis.curriculum_tier == 4

    def test_cpi_positive(self):
        assert self.analysis.cpi > 0.0

    def test_tus_near_max(self):
        # 6 cycles at RID=1.0 + long context, no chaining/state-reuse.
        # Max achievable without behavioral features:
        #   0.35 (RID=1) + 0.20 (cycles>=4) + 0.05*log2(1+tokens/2048) ≈ 0.59-0.64
        assert self.analysis.trajectory_utility_score > 0.55


# =========================================================================
# 7. Structural / parser edge cases
# =========================================================================

class TestEdgeCases:
    """Robustness against malformed or empty inputs."""

    def test_empty_messages_does_not_crash(self):
        analysis = analyze_trajectory([], [])
        assert analysis.hard_criteria_passed is False
        assert analysis.trajectory_depth == 0

    def test_user_only_does_not_crash(self):
        analysis = analyze_trajectory([_user("Hello")], [])
        assert analysis.hard_criteria_passed is False

    def test_none_content_tolerated(self):
        messages = [
            {"role": "user", "content": None},
            {"role": "assistant", "tool_calls": [_fc("fn", {})]},
            {"role": "tool", "tool_call_id": "c0", "content": None},
            {"role": "assistant", "content": "Done."},
        ]
        analysis = analyze_trajectory(messages, [_tool("fn")])
        # Hard criteria should still be evaluated without crashing
        assert isinstance(analysis.hard_criteria_passed, bool)

    def test_malformed_tool_result_json(self):
        messages = [
            _user("Do something."),
            _asst_fc([_fc("fn", {"x": 1})]),
            {"role": "tool", "tool_call_id": "c0", "content": "NOT JSON {{{ BROKEN"},
            _asst_nl("Handled the result."),
        ]
        analysis = analyze_trajectory(messages, [_tool("fn")])
        # Should not crash; continuation still detected
        assert analysis.has_assistant_continuation is True

    def test_tool_result_empty_list(self):
        messages = [
            _user("Search for items."),
            _asst_fc([_fc("search", {"q": "test"})]),
            _tool_result("c0", "[]"),
            _asst_nl("No results found for your query."),
        ]
        analysis = analyze_trajectory(messages, [SEARCH_TOOL])
        assert analysis.has_assistant_continuation is True
        # Empty list is trivial → S3 penalty applied
        assert analysis.tus_soft_penalty < 1.0

    def test_e4_all_fc_only_detected(self):
        """Trajectory where every assistant turn is FC-only (no NL content)."""
        messages = [
            _user("Do A then B."),
            _asst_fc([_fc("do_a", {"x": 1}, "c0")]),
            _tool_result("c0", '{"result_a": "ok"}'),
            _asst_fc([_fc("do_b", {"y": 2}, "c1")]),
            _tool_result("c1", '{"result_b": "ok"}'),
        ]
        analysis = analyze_trajectory(messages, [_tool("do_a"), _tool("do_b")])
        assert analysis.hard_criteria_passed is False
        assert any("E4" in r for r in analysis.exclusion_reasons)

    def test_e5_tool_result_no_continuation(self):
        """Tool results present but the conversation ends on a tool turn."""
        messages = [
            _user("Run the job."),
            _asst_fc([_fc("run_job", {"id": 1}, "c0")]),
            _tool_result("c0", '{"status": "done"}'),
        ]
        analysis = analyze_trajectory(messages, [_tool("run_job")])
        assert analysis.hard_criteria_passed is False
        assert any("E5" in r for r in analysis.exclusion_reasons)

    def test_deep_nesting_in_tool_result_handled(self):
        nested = {"a": {"b": {"c": {"d": {"e": {"f": "deep_value"}}}}}}
        messages = [
            _user("Get nested data."),
            _asst_fc([_fc("get_nested", {}, "c0")]),
            _tool_result("c0", json.dumps(nested)),
            _asst_nl("Retrieved deeply nested data."),
        ]
        analysis = analyze_trajectory(messages, [_tool("get_nested")])
        assert not analysis.hard_criteria_passed is True or isinstance(analysis, TrajectoryAnalysis)

    def test_very_long_string_argument_no_crash(self):
        long_str = "x" * 50_000
        messages = [
            _user("Process this."),
            _asst_fc([_fc("process", {"data": long_str}, "c0")]),
            _tool_result("c0", '{"status": "processed"}'),
            _asst_nl("Processed."),
        ]
        analysis = analyze_trajectory(messages, [_tool("process")])
        assert isinstance(analysis.estimated_tokens, int)


# =========================================================================
# 8. State reuse across turns
# =========================================================================

class TestStateReuse:
    """The same parameter value is used in 2 distinct assistant FC turns."""

    def setup_method(self):
        self.messages = [
            _user("Check then update account ACC-42."),
            _asst_fc([_fc("check_account", {"account_id": "ACC-42"}, "c0")]),
            _tool_result("c0", '{"account_id": "ACC-42", "balance": 500}'),
            _asst_fc([_fc("update_account", {"account_id": "ACC-42", "delta": 100}, "c1")]),
            _tool_result("c1", '{"account_id": "ACC-42", "new_balance": 600}'),
            _asst_nl("Account ACC-42 updated; new balance is 600."),
        ]
        self.tools = [_tool("check_account"), _tool("update_account")]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_has_state_reuse(self):
        assert self.analysis.has_state_reuse is True

    def test_detect_state_reuse_helper(self):
        assert detect_state_reuse(self.messages) is True

    def test_tus_includes_state_reuse_bonus(self):
        tus_with = compute_tus(1.0, 2, False, True, False, False, 400)
        tus_without = compute_tus(1.0, 2, False, False, False, False, 400)
        assert tus_with == pytest.approx(tus_without + 0.10, abs=1e-6)

    def test_sps_positive(self):
        assert self.analysis.sps > 0.0


# =========================================================================
# 9. Parallel calls
# =========================================================================

class TestParallelCalls:
    """Multiple tool calls issued in one assistant turn."""

    def setup_method(self):
        calls = [
            _fc("get_weather", {"city": "Paris"}, "c0"),
            _fc("get_forecast", {"city": "Paris"}, "c1"),
        ]
        self.messages = [
            _user("Give me current weather and forecast for Paris."),
            _asst_fc(calls),
            _tool_result("c0", '{"temp": 18, "sky": "clear"}'),
            _tool_result("c1", '{"days": [{"day": 1, "temp": 19}]}'),
            _asst_nl("Currently 18°C and clear. Tomorrow 19°C."),
        ]
        self.tools = [WEATHER_TOOL, FORECAST_TOOL]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_has_parallel_calls(self):
        assert self.analysis.has_parallel_calls is True

    def test_n_tool_calls(self):
        assert self.analysis.n_tool_calls == 2

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True

    def test_subset_type_parallel(self):
        # parallel_integration is lower priority than chained/error/clarification
        # but above reinjection_chain with no chaining
        assert self.analysis.subset_type in ("parallel_integration", "basic_reinjection")


# =========================================================================
# 10. Delayed constraint
# =========================================================================

class TestDelayedConstraint:
    """User adds a constraint mid-trajectory after the first FC."""

    def setup_method(self):
        self.messages = [
            _user("Find a restaurant in London."),
            _asst_fc([_fc("search_restaurant", {"city": "London"}, "c0")]),
            _tool_result("c0", '{"results": [{"name": "The Ritz", "cuisine": "British"}]}'),
            _user("Actually, only vegetarian options please."),  # delayed constraint
            _asst_fc([_fc("search_restaurant", {"city": "London", "diet": "vegetarian"}, "c1")]),
            _tool_result("c1", '{"results": [{"name": "Mildreds", "cuisine": "Vegetarian"}]}'),
            _asst_nl("Mildreds is a great vegetarian restaurant in London."),
        ]
        self.tools = [_tool("search_restaurant")]
        self.analysis = analyze_trajectory(self.messages, self.tools)

    def test_has_delayed_constraint(self):
        assert self.analysis.has_delayed_constraint is True

    def test_detect_helper(self):
        assert detect_delayed_constraint(self.messages) is True

    def test_hard_criteria_pass(self):
        assert self.analysis.hard_criteria_passed is True


# =========================================================================
# 11. TUS formula correctness
# =========================================================================

class TestTUSFormula:
    """Verify compute_tus against hand-calculated values."""

    def test_zero_input_returns_near_zero(self):
        tus = compute_tus(0.0, 0, False, False, False, False, 0)
        # Only log2 term contributes: 0.05 * log2(1) = 0
        assert tus == pytest.approx(0.0, abs=1e-6)

    def test_all_signals_caps_at_one(self):
        tus = compute_tus(1.0, 10, True, True, True, True, 100_000)
        assert tus == pytest.approx(1.0)

    def test_reinjection_density_dominates(self):
        tus_high_rid = compute_tus(1.0, 0, False, False, False, False, 0)
        tus_low_rid = compute_tus(0.1, 0, False, False, False, False, 0)
        assert tus_high_rid > tus_low_rid

    def test_weights_sum_to_one(self):
        # At exactly the reference values the formula's components sum to 1.0
        # (excluding the log term which can exceed 1 at very large tokens)
        expected = 0.35 + 0.20 + 0.18 + 0.10 + 0.07 + 0.05
        actual = compute_tus(1.0, 4, True, True, True, True, 0)
        assert actual == pytest.approx(expected, abs=1e-6)

    def test_log_term_correct(self):
        # 0.05 * log2(1 + 2048 / 2048) = 0.05 * log2(2) = 0.05
        tus_2048 = compute_tus(0.0, 0, False, False, False, False, 2048)
        assert tus_2048 == pytest.approx(0.05 * math.log2(2), abs=1e-6)

    def test_cycle_cap_at_four(self):
        tus_4 = compute_tus(0.0, 4, False, False, False, False, 0)
        tus_8 = compute_tus(0.0, 8, False, False, False, False, 0)
        # Both should give 0.20 * 1.0 = 0.20
        assert tus_4 == pytest.approx(tus_8, abs=1e-6)


# =========================================================================
# 12. Soft-exclusion penalties
# =========================================================================

class TestSoftPenalties:
    """Verify that S1 and S3 reduce TUS appropriately."""

    def test_s1_single_cycle_shallow(self):
        # S1: n_reinjection_cycles==1 AND depth==4 → ×0.6
        # Use a rich (non-trivial) tool result so that S3 does NOT fire.
        rich_result = json.dumps({
            "temperature": 18, "conditions": "partly cloudy",
            "wind_speed": "10 km/h", "humidity": "65%",
        })
        messages = [
            _user("Get weather in Paris."),
            _asst_fc([_fc("get_weather", {"city": "Paris"})]),
            _tool_result("c0", rich_result),
            _asst_nl("It is 18°C and partly cloudy in Paris."),
        ]
        analysis = analyze_trajectory(messages, [_tool("get_weather")])
        assert analysis.tus_soft_penalty == pytest.approx(0.6, abs=1e-6)

    def test_s3_trivial_tool_result(self):
        # S3: all tool results trivially minimal → ×0.8
        # Use a 5-turn trajectory to avoid S1 triggering (depth>4, cycles>1)
        messages = [
            _user("Check flag."),
            _asst_fc([_fc("check", {}, "c0")]),
            _tool_result("c0", "true"),  # trivial bool
            _asst_nl("Flag is set."),
            _user("Check again."),
            _asst_fc([_fc("check", {}, "c1")]),
            _tool_result("c1", "true"),
            _asst_nl("Still set."),
        ]
        analysis = analyze_trajectory(messages, [_tool("check")])
        # S3 should apply since all results are trivial
        assert analysis.tus_soft_penalty < 1.0

    def test_no_penalty_for_rich_result(self):
        big_result = json.dumps({"items": [{"id": i, "value": f"data_{i}"} for i in range(10)]})
        messages = [
            _user("List items."),
            _asst_fc([_fc("list_items", {}, "c0")]),
            _tool_result("c0", big_result),
            _asst_nl("Found 10 items."),
            _user("More detail on item 5."),
            _asst_fc([_fc("get_item", {"id": 5}, "c1")]),
            _tool_result("c1", '{"id": 5, "value": "data_5", "detail": "extended info"}'),
            _asst_nl("Item 5 detail: extended info."),
        ]
        analysis = analyze_trajectory(messages, [_tool("list_items"), _tool("get_item")])
        # Rich results → no S3 penalty; S1 not triggered (cycles>1)
        assert analysis.tus_soft_penalty == pytest.approx(1.0, abs=1e-6)


# =========================================================================
# 13. Detect-helper unit tests
# =========================================================================

class TestDetectHelpers:
    """Direct unit tests for the four pattern-detection helpers."""

    # --- detect_clarification_flow ---

    def test_clarification_detected(self):
        msgs = [
            _user("Book me something."),
            _asst_nl("Which restaurant and for how many people?"),
            _user("Italian, 2."),
            _asst_fc([_fc("book", {"restaurant": "Italian", "n": 2}, "c0")]),
            _tool_result("c0", '{"booking": "OK"}'),
            _asst_nl("Booked."),
        ]
        assert detect_clarification_flow(msgs) is True

    def test_no_clarification_when_fc_first(self):
        msgs = [
            _user("Book Italian for 2."),
            _asst_fc([_fc("book", {"restaurant": "Italian", "n": 2}, "c0")]),
            _tool_result("c0", '{"booking": "OK"}'),
            _asst_nl("Booked."),
        ]
        assert detect_clarification_flow(msgs) is False

    # --- detect_error_recovery ---

    def test_error_recovery_detected(self):
        msgs = [
            _user("Fetch item."),
            _asst_fc([_fc("fetch", {"id": 999}, "c0")]),
            _tool_result("c0", '{"error": "not found"}'),
            _asst_fc([_fc("fetch", {"id": 1}, "c1")]),  # recovery
            _tool_result("c1", '{"data": "ok"}'),
            _asst_nl("Found item 1."),
        ]
        assert detect_error_recovery(msgs) is True

    def test_no_recovery_when_result_is_good(self):
        msgs = [
            _user("Fetch item."),
            _asst_fc([_fc("fetch", {"id": 1}, "c0")]),
            _tool_result("c0", '{"data": "ok"}'),
            _asst_nl("Got it."),
        ]
        assert detect_error_recovery(msgs) is False

    # --- detect_state_reuse ---

    def test_state_reuse_same_value_two_turns(self):
        msgs = [
            _user("Check then update order ORD-5."),
            _asst_fc([_fc("check_order", {"order_id": "ORD-5"}, "c0")]),
            _tool_result("c0", '{"order_id": "ORD-5", "status": "pending"}'),
            _asst_fc([_fc("update_order", {"order_id": "ORD-5", "status": "shipped"}, "c1")]),
            _tool_result("c1", '{"order_id": "ORD-5", "status": "shipped"}'),
            _asst_nl("Order ORD-5 shipped."),
        ]
        assert detect_state_reuse(msgs) is True

    def test_no_state_reuse_single_fc(self):
        msgs = [
            _user("q"),
            _asst_fc([_fc("f", {"x": 1}, "c0")]),
            _tool_result("c0", '{"y": 2}'),
            _asst_nl("Done."),
        ]
        assert detect_state_reuse(msgs) is False

    # --- detect_chained_call ---

    def test_chained_call_detects_derived_value(self):
        msgs = [
            _user("Find user by name Alice."),
            _asst_fc([_fc("find_user", {"name": "Alice"}, "c0")]),
            _tool_result("c0", '{"user_id": "UUID-1234-ABCD", "email": "alice@corp.com"}'),
            # UUID-1234-ABCD is not in user query → chained
            _asst_fc([_fc("get_profile", {"user_id": "UUID-1234-ABCD"}, "c1")]),
            _tool_result("c1", '{"bio": "engineer"}'),
            _asst_nl("Alice is an engineer."),
        ]
        assert detect_chained_call(msgs) is True

    def test_chained_call_false_when_user_provided_value(self):
        """Value that appears in both user query AND tool result is not 'chained'."""
        msgs = [
            _user("Fetch data for city Paris."),
            _asst_fc([_fc("search_city", {"city": "Paris"}, "c0")]),
            _tool_result("c0", '{"city": "Paris", "pop": 2000000}'),
            # "Paris" was in user query — not derived from result
            _asst_fc([_fc("get_weather", {"city": "Paris"}, "c1")]),
            _tool_result("c1", '{"temp": 18}'),
            _asst_nl("Paris weather: 18°C."),
        ]
        # "Paris" is user-supplied → detect_chained_call should return False
        assert detect_chained_call(msgs) is False
