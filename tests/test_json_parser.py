"""Tests for the model-output JSON parser.

These don't require a model; they exercise the parsing strategies against
realistic-but-pathological strings.
"""

from __future__ import annotations

from toolcall_lm.validators.json_parser import parse_tool_calls


def test_clean_json_object():
    candidates = parse_tool_calls('{"name": "get_weather", "arguments": {"city": "Mumbai"}}')
    assert len(candidates) == 1
    assert candidates[0].parsed == {"name": "get_weather", "arguments": {"city": "Mumbai"}}


def test_qwen_tagged_call():
    text = (
        "Sure, here you go:\n"
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Delhi"}}</tool_call>'
    )
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert candidates[0].parsed["name"] == "get_weather"


def test_fenced_json():
    text = 'thinking...\n```json\n{"name": "ping", "arguments": {}}\n```\n'
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert candidates[0].parsed["name"] == "ping"


def test_args_as_json_string():
    text = '{"name": "x", "arguments": "{\\"a\\": 1}"}'
    candidates = parse_tool_calls(text)
    assert candidates[0].parsed["arguments"] == {"a": 1}


def test_invalid_json_returns_error_candidate():
    candidates = parse_tool_calls("{not real json")
    # We should still report something — just that it failed to parse.
    assert len(candidates) >= 1
    assert candidates[0].parsed is None
    assert candidates[0].error is not None


def test_no_json_at_all_returns_empty():
    candidates = parse_tool_calls("Hello there, no tool today.")
    assert candidates == []


def test_array_of_calls():
    text = '[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {"x": 1}}]'
    candidates = parse_tool_calls(text)
    assert len(candidates) == 2
    assert [c.parsed["name"] for c in candidates] == ["a", "b"]
