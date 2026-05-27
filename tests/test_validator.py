"""Tests for tool_call_validator: schema conformance + classification."""

from __future__ import annotations

from toolcall_lm.validators.json_parser import ToolCallCandidate
from toolcall_lm.validators.tool_call_validator import (
    CATEGORY_INVALID_JSON,
    CATEGORY_MISSING_ARGS,
    CATEGORY_TYPE_MISMATCH,
    CATEGORY_WRONG_TOOL,
    validate_call,
)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


def _cand(parsed):
    return ToolCallCandidate(raw_span="", parsed=parsed)


def test_valid_call_is_valid():
    cand = _cand({"name": "get_weather", "arguments": {"city": "Mumbai"}})
    r = validate_call(cand, [WEATHER_TOOL])
    assert r.valid
    assert r.matched_tool == "get_weather"


def test_unknown_tool_flags_wrong_tool():
    cand = _cand({"name": "translate", "arguments": {}})
    r = validate_call(cand, [WEATHER_TOOL])
    assert not r.valid
    assert CATEGORY_WRONG_TOOL in r.categories


def test_missing_required_arg():
    cand = _cand({"name": "get_weather", "arguments": {}})
    r = validate_call(cand, [WEATHER_TOOL])
    assert not r.valid
    assert CATEGORY_MISSING_ARGS in r.categories


def test_type_mismatch_flags_type_mismatch():
    cand = _cand({"name": "get_weather", "arguments": {"city": 42}})
    r = validate_call(cand, [WEATHER_TOOL])
    assert not r.valid
    assert CATEGORY_TYPE_MISMATCH in r.categories


def test_parse_failure_propagates_invalid_json():
    cand = ToolCallCandidate(raw_span="{", parsed=None, error="boom")
    r = validate_call(cand, [WEATHER_TOOL])
    assert not r.valid
    assert CATEGORY_INVALID_JSON in r.categories


def test_expected_tool_name_enforces_wrong_tool():
    cand = _cand({"name": "get_weather", "arguments": {"city": "X"}})
    r = validate_call(cand, [WEATHER_TOOL], expected_tool_name="send_email")
    assert not r.valid
    assert CATEGORY_WRONG_TOOL in r.categories
