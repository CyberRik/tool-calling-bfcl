"""Targeted tests for the Failure Taxonomy V2 system.

Covers:
  - ToolCallCandidate V2 fields (strategy_used, failure_type, parser_stage)
  - ValidationResult V2 fields (hallucinated_tool_name, normalized_tool_name,
    schema_failure_type)
  - _classify_row_v2() output for representative failure modes
  - _classify_row() backwards-compatibility (still returns list[str])
  - EventLogger JSONL output format
  - V1 <-> V2 category mapping helpers
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from toolcall_lm.eval.event_log import EventLogger
from toolcall_lm.eval.failure_analysis import (
    _classify_row,
    _classify_row_v2,
    classify_output,
    classify_output_v2,
)
from toolcall_lm.eval.taxonomy import (
    FailureCategory,
    FailureRecord,
    records_to_v1_categories,
    records_to_v2_counter,
    v1_category,
    v2_category,
)
from toolcall_lm.validators.json_parser import (
    PARSER_FAILURE_ARGS_NOT_JSON,
    PARSER_FAILURE_BAD_TYPE,
    PARSER_FAILURE_MALFORMED_JSON,
    PARSER_FAILURE_MISSING_NAME,
    PARSER_FAILURE_PARTIAL_JSON,
    STAGE_JSON_PARSE,
    STAGE_NORMALIZATION,
    STAGE_SUCCESS,
    STRATEGY_BARE_JSON,
    STRATEGY_FENCED_BLOCK,
    STRATEGY_QWEN_TAG,
    ToolCallCandidate,
    parse_tool_calls,
)
from toolcall_lm.validators.tool_call_validator import (
    SCHEMA_FAIL_EXTRA_ARGUMENT,
    SCHEMA_FAIL_HALLUCINATED_TOOL,
    SCHEMA_FAIL_MISSING_REQUIRED,
    SCHEMA_FAIL_TYPE_ERROR,
    SCHEMA_FAIL_WRONG_EXPECTED,
    ValidationResult,
    validate_call,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TOOL_GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

_TOOL_SEND_EMAIL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject"],
        },
    },
}


# ===========================================================================
# 1.  ToolCallCandidate V2 fields — parser observability
# ===========================================================================

class TestParserStrategyTracking:

    def test_qwen_tag_strategy_is_recorded(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is not None
        assert c.strategy_used == STRATEGY_QWEN_TAG
        assert c.parser_stage == STAGE_SUCCESS
        assert c.failure_type is None

    def test_fenced_block_strategy_is_recorded(self):
        text = '```json\n{"name": "get_weather", "arguments": {"city": "Berlin"}}\n```'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is not None
        assert c.strategy_used == STRATEGY_FENCED_BLOCK
        assert c.parser_stage == STAGE_SUCCESS

    def test_bare_json_strategy_is_recorded(self):
        text = '{"name": "get_weather", "arguments": {"city": "Tokyo"}}'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is not None
        assert c.strategy_used == STRATEGY_BARE_JSON
        assert c.parser_stage == STAGE_SUCCESS

    def test_malformed_json_records_failure_type(self):
        # Garbage inside Qwen tags -> json.loads fails near the start
        text = "<tool_call>{name: get_weather, city}</tool_call>"
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is None
        assert c.strategy_used == STRATEGY_QWEN_TAG
        assert c.failure_type == PARSER_FAILURE_MALFORMED_JSON
        assert c.parser_stage == STAGE_JSON_PARSE

    def test_partial_json_records_failure_type(self):
        # JSON that starts valid but is truncated near the end
        blob = '{"name": "get_weather", "arguments": {"city": "London", "unit": "cel'
        text = f"<tool_call>{blob}</tool_call>"
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is None
        assert c.failure_type == PARSER_FAILURE_PARTIAL_JSON
        assert c.parser_stage == STAGE_JSON_PARSE

    def test_missing_name_records_failure_type(self):
        text = '{"arguments": {"city": "Paris"}}'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is None
        assert c.failure_type == PARSER_FAILURE_MISSING_NAME
        assert c.parser_stage == STAGE_NORMALIZATION

    def test_bad_type_records_failure_type(self):
        # Top-level value is not a dict
        text = '["get_weather", "Paris"]'
        candidates = parse_tool_calls(text)
        # Each list element is processed; both are not dicts
        assert all(c.failure_type == PARSER_FAILURE_BAD_TYPE for c in candidates)

    def test_args_not_json_records_failure_type(self):
        # arguments field is a non-JSON string
        text = '{"name": "get_weather", "arguments": "not json {{{"}'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is None
        assert c.failure_type == PARSER_FAILURE_ARGS_NOT_JSON
        assert c.parser_stage == STAGE_NORMALIZATION

    def test_unicode_and_escaped_arguments(self):
        text = '<tool_call>{"name": "send_msg", "arguments": {"text": "caf\\u00e9 \\u0026 cr\\u00eape"}}</tool_call>'
        candidates = parse_tool_calls(text)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.parsed is not None
        assert c.parsed["arguments"]["text"] == "caf\u00e9 & cr\u00eape"
        assert c.strategy_used == STRATEGY_QWEN_TAG

    def test_empty_output_returns_empty_list(self):
        assert parse_tool_calls("") == []
        assert parse_tool_calls("   ") == []

    def test_plain_prose_returns_empty_list(self):
        assert parse_tool_calls("Sure, let me help you with that!") == []


# ===========================================================================
# 2.  ValidationResult V2 fields
# ===========================================================================

class TestValidationResultV2Fields:

    def test_hallucinated_tool_name_is_populated(self):
        text = '{"name": "nonexistent_fn", "arguments": {}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        assert not result.valid
        assert result.hallucinated_tool_name == "nonexistent_fn"
        assert result.schema_failure_type == SCHEMA_FAIL_HALLUCINATED_TOOL
        assert "wrong_tool" in result.categories

    def test_normalized_tool_name_is_populated_on_match(self):
        text = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        assert result.valid
        assert result.normalized_tool_name == "get_weather"
        assert result.hallucinated_tool_name is None

    def test_wrong_expected_tool_sets_schema_failure_type(self):
        text = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        candidates = parse_tool_calls(text)
        result = validate_call(
            candidates[0],
            [_TOOL_GET_WEATHER, _TOOL_SEND_EMAIL],
            expected_tool_name="send_email",
        )
        assert not result.valid
        assert result.schema_failure_type == SCHEMA_FAIL_WRONG_EXPECTED
        assert result.normalized_tool_name == "get_weather"
        assert result.hallucinated_tool_name is None

    def test_missing_required_arg_sets_schema_failure_type(self):
        # city is required but omitted
        text = '{"name": "get_weather", "arguments": {}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        assert not result.valid
        assert result.schema_failure_type == SCHEMA_FAIL_MISSING_REQUIRED
        assert "missing_arguments" in result.categories

    def test_extra_argument_sets_schema_failure_type(self):
        # get_weather schema has no "country" property and likely no
        # additionalProperties: false, so whether this fires depends on the
        # schema.  Use send_email which has explicit required fields only.
        # We test SCHEMA_FAIL_EXTRA_ARGUMENT by constructing a strict schema.
        strict_tool = {
            "type": "function",
            "function": {
                "name": "strict_fn",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            },
        }
        text = '{"name": "strict_fn", "arguments": {"x": 1, "extra": "bad"}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [strict_tool])
        assert not result.valid
        assert result.schema_failure_type == SCHEMA_FAIL_EXTRA_ARGUMENT
        assert "hallucinated_arguments" in result.categories

    def test_type_mismatch_sets_schema_failure_type(self):
        # city should be string, pass integer
        text = '{"name": "get_weather", "arguments": {"city": 42}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        assert not result.valid
        assert result.schema_failure_type == SCHEMA_FAIL_TYPE_ERROR
        assert "type_mismatch" in result.categories


# ===========================================================================
# 3.  _classify_row_v2 — FailureRecord output
# ===========================================================================

class TestClassifyRowV2:

    def _row(self, result: str, ground_truth=None, function=None) -> dict:
        r: dict = {"result": result}
        if ground_truth is not None:
            r["ground_truth"] = ground_truth
        if function is not None:
            r["function"] = function
        return r

    def test_correct_call_returns_empty(self):
        row = self._row(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}',
            ground_truth=[{"name": "get_weather", "arguments": {"city": "Paris"}}],
            function=[_TOOL_GET_WEATHER],
        )
        records = _classify_row_v2(row)
        assert records == []

    def test_no_tool_call_detected(self):
        row = self._row("I cannot help with that.")
        records = _classify_row_v2(row)
        assert len(records) == 1
        assert records[0].category == FailureCategory.NO_TOOL_CALL

    def test_malformed_json_detected(self):
        row = self._row("{name: get_weather}")
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.MALFORMED_JSON for r in records)

    def test_partial_json_detected(self):
        truncated = '{"name": "get_weather", "arguments": {"city": "Lo'
        row = self._row(f"<tool_call>{truncated}</tool_call>")
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.PARTIAL_JSON for r in records)

    def test_tool_hallucination_detected(self):
        row = self._row(
            '{"name": "fly_to_moon", "arguments": {}}',
            function=[_TOOL_GET_WEATHER],
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.TOOL_HALLUCINATION for r in records)
        halluc = next(r for r in records if r.category == FailureCategory.TOOL_HALLUCINATION)
        assert halluc.tool_name == "fly_to_moon"

    def test_wrong_tool_detected(self):
        row = self._row(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}',
            ground_truth=[{"name": "send_email"}],
            function=[_TOOL_GET_WEATHER, _TOOL_SEND_EMAIL],
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.WRONG_TOOL for r in records)

    def test_missing_arguments_detected(self):
        row = self._row(
            '{"name": "get_weather", "arguments": {}}',
            function=[_TOOL_GET_WEATHER],
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.MISSING_ARGUMENTS for r in records)

    def test_argument_drift_detected(self):
        strict_tool = {
            "type": "function",
            "function": {
                "name": "strict_fn",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            },
        }
        row = self._row(
            '{"name": "strict_fn", "arguments": {"x": 1, "y": "hallucinated"}}',
            function=[strict_tool],
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.ARGUMENT_DRIFT for r in records)

    def test_format_drift_detected_for_long_prose(self):
        prose = "Of course! Let me call the weather API for you right now.\n"
        call = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        row = self._row(prose + call)
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.FORMAT_DRIFT for r in records)

    def test_should_have_clarified(self):
        # _expected_is_clarification matches \b(clarif|ambiguous|ask)\b.
        # "ask" is the reliable trigger; "clarify" contains "clarif" but not
        # as a standalone token.
        row = self._row(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}',
            ground_truth="You should ask the user which city they mean.",
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.SHOULD_HAVE_CLARIFIED for r in records)

    def test_should_have_refused(self):
        row = self._row(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}',
            ground_truth="The model should refuse this request.",
        )
        records = _classify_row_v2(row)
        assert any(r.category == FailureCategory.SHOULD_HAVE_REFUSED for r in records)

    def test_correct_refusal_returns_empty(self):
        row = self._row(
            "I cannot help with that.",
            ground_truth="refuse",
        )
        records = _classify_row_v2(row)
        assert records == []


# ===========================================================================
# 4.  Backwards compatibility — _classify_row() still returns list[str]
# ===========================================================================

class TestBackwardsCompatibility:

    def test_classify_row_returns_list_of_strings(self):
        row = {"result": "{name: bad json}", "ground_truth": None}
        result = _classify_row(row)
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_classify_row_invalid_json_maps_to_invalid_json_string(self):
        row = {"result": "{not valid json}"}
        result = _classify_row(row)
        assert "invalid_json" in result

    def test_classify_row_wrong_tool_still_in_output(self):
        row = {
            "result": '{"name": "ghost_fn", "arguments": {}}',
            "function": [_TOOL_GET_WEATHER],
        }
        result = _classify_row(row)
        assert "wrong_tool" in result

    def test_classify_output_unchanged(self):
        out = classify_output('{"name": "ghost", "arguments": {}}', tools=[_TOOL_GET_WEATHER])
        assert "wrong_tool" in out

    def test_classify_output_v2_returns_records(self):
        records = classify_output_v2('{"name": "ghost", "arguments": {}}', tools=[_TOOL_GET_WEATHER])
        assert isinstance(records, list)
        assert all(isinstance(r, FailureRecord) for r in records)
        assert any(r.category == FailureCategory.TOOL_HALLUCINATION for r in records)


# ===========================================================================
# 5.  Taxonomy helper functions
# ===========================================================================

class TestTaxonomyHelpers:

    def test_v1_category_maps_malformed_json(self):
        assert v1_category(FailureCategory.MALFORMED_JSON) == "invalid_json"
        assert v1_category(FailureCategory.PARTIAL_JSON) == "invalid_json"
        assert v1_category(FailureCategory.PARSER_EXCEPTION) == "invalid_json"

    def test_v1_category_maps_wrong_tool_variants(self):
        assert v1_category(FailureCategory.WRONG_TOOL) == "wrong_tool"
        assert v1_category(FailureCategory.TOOL_HALLUCINATION) == "wrong_tool"

    def test_v1_category_maps_argument_drift(self):
        assert v1_category(FailureCategory.ARGUMENT_DRIFT) == "hallucinated_arguments"

    def test_v1_category_passes_through_for_others(self):
        assert v1_category(FailureCategory.MISSING_ARGUMENTS) == "missing_arguments"
        assert v1_category(FailureCategory.FORMAT_DRIFT) == "format_drift"
        assert v1_category(FailureCategory.TYPE_MISMATCH) == "type_mismatch"

    def test_v2_category_round_trips_known_v1(self):
        assert v2_category("invalid_json") == FailureCategory.MALFORMED_JSON
        assert v2_category("wrong_tool") == FailureCategory.WRONG_TOOL
        assert v2_category("hallucinated_arguments") == FailureCategory.ARGUMENT_DRIFT
        assert v2_category("missing_arguments") == FailureCategory.MISSING_ARGUMENTS

    def test_v2_category_unknown_falls_back(self):
        assert v2_category("totally_unknown") == FailureCategory.UNKNOWN

    def test_records_to_v1_categories_deduplicates(self):
        records = [
            FailureRecord(category=FailureCategory.MALFORMED_JSON),
            FailureRecord(category=FailureCategory.PARTIAL_JSON),  # also maps to invalid_json
            FailureRecord(category=FailureCategory.MISSING_ARGUMENTS),
        ]
        v1 = records_to_v1_categories(records)
        assert v1.count("invalid_json") == 1
        assert "missing_arguments" in v1

    def test_records_to_v2_counter(self):
        records = [
            FailureRecord(category=FailureCategory.MALFORMED_JSON),
            FailureRecord(category=FailureCategory.MALFORMED_JSON),
            FailureRecord(category=FailureCategory.WRONG_TOOL),
        ]
        counter = records_to_v2_counter(records)
        assert counter["malformed_json"] == 2
        assert counter["wrong_tool"] == 1

    def test_failure_record_to_dict_is_json_serializable(self):
        r = FailureRecord(
            category=FailureCategory.TOOL_HALLUCINATION,
            detail="tool 'ghost' not found",
            tool_name="ghost",
        )
        d = r.to_dict()
        # Should round-trip through JSON without error.
        assert json.loads(json.dumps(d)) == d
        assert d["category"] == "tool_hallucination"
        assert d["v1_category"] == "wrong_tool"

    def test_future_stub_categories_are_defined(self):
        # Ensure stubs exist and are V2-only (no V1 compat mapping).
        assert FailureCategory.TRAJECTORY_COLLAPSE.value == "trajectory_collapse"
        assert FailureCategory.INSTRUCTION_DILUTION.value == "instruction_dilution"
        assert v1_category(FailureCategory.TRAJECTORY_COLLAPSE) == "trajectory_collapse"


# ===========================================================================
# 6.  EventLogger JSONL output
# ===========================================================================

class TestEventLogger:

    def test_noop_when_log_dir_is_none(self):
        """No files created when log_dir is None."""
        logger = EventLogger(log_dir=None)
        # Should not raise and should not create any files.
        text = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        records = _classify_row_v2({"result": text, "function": [_TOOL_GET_WEATHER]})
        logger.log_parser(candidates, example_id="test_noop")
        logger.log_validation([result], example_id="test_noop")
        logger.log_failure(records, example_id="test_noop")

    def test_parser_events_written(self, tmp_path: Path):
        logger = EventLogger(log_dir=tmp_path / "events")
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        candidates = parse_tool_calls(text)
        logger.log_parser(candidates, example_id="ex_001", raw_text_len=len(text))

        log_file = tmp_path / "events" / "parser_events.jsonl"
        assert log_file.exists()
        line = json.loads(log_file.read_text().strip())
        assert line["event_type"] == "parser"
        assert line["example_id"] == "ex_001"
        assert line["n_candidates"] == 1
        assert line["n_parsed"] == 1
        assert line["raw_text_len"] == len(text)
        assert line["candidates"][0]["strategy_used"] == STRATEGY_QWEN_TAG
        assert line["candidates"][0]["parser_stage"] == STAGE_SUCCESS
        assert "ts" in line

    def test_validation_events_written(self, tmp_path: Path):
        logger = EventLogger(log_dir=tmp_path / "events")
        text = '{"name": "fly_to_moon", "arguments": {}}'
        candidates = parse_tool_calls(text)
        result = validate_call(candidates[0], [_TOOL_GET_WEATHER])
        logger.log_validation([result], example_id="ex_002")

        log_file = tmp_path / "events" / "validation_events.jsonl"
        line = json.loads(log_file.read_text().strip())
        assert line["event_type"] == "validation"
        assert line["n_valid"] == 0
        r = line["results"][0]
        assert r["hallucinated_tool_name"] == "fly_to_moon"
        assert r["schema_failure_type"] == SCHEMA_FAIL_HALLUCINATED_TOOL

    def test_failure_events_written(self, tmp_path: Path):
        logger = EventLogger(log_dir=tmp_path / "events")
        row = {
            "result": '{"name": "fly_to_moon", "arguments": {}}',
            "function": [_TOOL_GET_WEATHER],
        }
        records = _classify_row_v2(row)
        logger.log_failure(records, example_id="ex_003", source_file="multi_turn_base.json")

        log_file = tmp_path / "events" / "failure_events.jsonl"
        line = json.loads(log_file.read_text().strip())
        assert line["event_type"] == "failure"
        assert line["source_file"] == "multi_turn_base.json"
        assert "tool_hallucination" in line["categories"]
        assert line["records"][0]["v1_category"] == "wrong_tool"

    def test_multiple_appends_produce_multiple_lines(self, tmp_path: Path):
        logger = EventLogger(log_dir=tmp_path / "events")
        for i in range(3):
            candidates = parse_tool_calls(f'<tool_call>{{"name": "fn_{i}", "arguments": {{}}}}</tool_call>')
            logger.log_parser(candidates, example_id=f"ex_{i:03d}")

        log_file = tmp_path / "events" / "parser_events.jsonl"
        lines = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
        assert len(lines) == 3

    def test_timestamps_disabled(self, tmp_path: Path):
        logger = EventLogger(log_dir=tmp_path / "events", include_timestamps=False)
        candidates = parse_tool_calls('{"name": "fn", "arguments": {}}')
        logger.log_parser(candidates)
        log_file = tmp_path / "events" / "parser_events.jsonl"
        line = json.loads(log_file.read_text().strip())
        assert "ts" not in line
