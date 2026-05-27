"""Tests for schema validation + preprocess converters.

These don't load a model. They verify that our data layer turns realistic
raw rows into valid examples.
"""

from __future__ import annotations

import json

import pytest

from toolcall_lm.data.preprocess import _normalize_row
from toolcall_lm.data.schema import validate_example


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def test_minimal_valid_example_validates():
    row = {
        "tools": [WEATHER_TOOL],
        "messages": [
            {"role": "user", "content": "weather in mumbai"},
            {"role": "assistant", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": "Mumbai"}),
                },
            }]},
        ],
    }
    ex = validate_example(row)
    assert len(ex.messages) == 2


def test_assistant_without_content_or_tool_calls_rejected():
    bad = {
        "tools": [],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant"},
        ],
    }
    with pytest.raises(ValueError):
        validate_example(bad)


def test_arguments_must_be_valid_json_string():
    bad = {
        "tools": [],
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "x", "arguments": "{not json"},
            }]},
        ],
    }
    with pytest.raises(ValueError):
        validate_example(bad)


def test_normalize_openai_shape_passes_through():
    row = {
        "tools": [WEATHER_TOOL],
        "messages": [
            {"role": "user", "content": "weather?"},
            # Note: arguments as dict — normalizer must stringify it.
            {"role": "assistant", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "X"}},
            }]},
        ],
    }
    norm = _normalize_row(row)
    args = norm["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str)
    assert json.loads(args) == {"city": "X"}


def test_normalize_sharegpt():
    row = {
        "conversations": [
            {"from": "human", "value": "hi"},
            {"from": "gpt", "value": "hello"},
        ]
    }
    norm = _normalize_row(row)
    assert norm["messages"][0] == {"role": "user", "content": "hi"}
    assert norm["messages"][1] == {"role": "assistant", "content": "hello"}


def test_normalize_alpaca_with_json_output():
    row = {
        "instruction": "weather",
        "input": "Mumbai",
        "output": json.dumps({"name": "get_weather", "arguments": {"city": "Mumbai"}}),
    }
    norm = _normalize_row(row)
    assistant = norm["messages"][1]
    assert "tool_calls" in assistant
    assert assistant["tool_calls"][0]["function"]["name"] == "get_weather"
