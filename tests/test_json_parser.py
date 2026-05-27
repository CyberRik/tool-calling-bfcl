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


def test_multiple_tool_call_tags():
    """Two consecutive <tool_call> blocks — parallel calls."""
    text = (
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "London"}}</tool_call>'
    )
    candidates = parse_tool_calls(text)
    assert len(candidates) == 2
    names = [c.parsed["name"] for c in candidates]
    assert names == ["get_weather", "get_weather"]
    cities = [c.parsed["arguments"]["city"] for c in candidates]
    assert set(cities) == {"Paris", "London"}


def test_unicode_in_arguments():
    """Unicode characters in argument values must round-trip correctly."""
    text = '<tool_call>{"name": "translate", "arguments": {"text": "日本語テスト", "target": "en"}}</tool_call>'
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert candidates[0].parsed["arguments"]["text"] == "日本語テスト"


def test_escaped_quotes_in_arguments():
    """Arguments containing escaped double-quotes must parse correctly."""
    text = r'<tool_call>{"name": "search", "arguments": {"query": "say \"hello\" to me"}}</tool_call>'
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert candidates[0].parsed["arguments"]["query"] == 'say "hello" to me'


def test_partial_json_returns_error_candidate():
    """Truncated JSON (opener but no closer) must produce an error candidate."""
    candidates = parse_tool_calls('{"name": "get_weather", "arguments": {"city":')
    assert len(candidates) >= 1
    assert candidates[0].parsed is None
    assert candidates[0].error is not None


def test_partial_tool_call_tag_returns_error_candidate():
    """Truncated <tool_call> content must produce an error candidate."""
    candidates = parse_tool_calls('<tool_call>{"name": "fn", "arguments": {')
    assert len(candidates) >= 1
    assert candidates[0].parsed is None


def test_multiline_string_in_arguments():
    """Arguments with embedded newlines (JSON-escaped) must parse correctly."""
    import json
    payload = json.dumps({"query": "line one\nline two\nline three"})
    text = f"<tool_call>{{\"name\": \"search\", \"arguments\": {payload}}}</tool_call>"
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert "\n" in candidates[0].parsed["arguments"]["query"]


def test_nested_json_arguments():
    """Deeply nested argument structures must parse without error."""
    import json
    args = json.dumps({"filters": {"range": {"start": "2024-01-01", "end": "2024-12-31"}, "active": True}})
    text = f'<tool_call>{{"name": "search", "arguments": {args}}}</tool_call>'
    candidates = parse_tool_calls(text)
    assert len(candidates) == 1
    assert candidates[0].parsed["arguments"]["filters"]["range"]["start"] == "2024-01-01"
