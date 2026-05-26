"""Representative conversations for masking verification (importable from tests)."""

from __future__ import annotations

import json

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search internal documentation.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

EXAMPLE_SINGLE_TOOL_CALL = {
    "tools": [WEATHER_TOOL],
    "messages": [
        {"role": "user", "content": "What is the weather in Mumbai?"},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": "Mumbai"}),
                },
            }],
        },
    ],
}

EXAMPLE_MULTI_TURN_TOOLS = {
    "tools": [WEATHER_TOOL, SEARCH_TOOL],
    "messages": [
        {"role": "user", "content": "Weather in Delhi and docs about monsoons."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Delhi"}),
                    },
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "arguments": json.dumps({"query": "monsoon patterns"}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "get_weather",
            "content": json.dumps({"temp_c": 32, "condition": "haze"}),
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "search_docs",
            "content": "Monsoon arrives in June across north India.",
        },
        {
            "role": "assistant",
            "content": (
                "Delhi is 32C and hazy. Docs note the monsoon typically arrives in June."
            ),
        },
    ],
}

EXAMPLE_ASSISTANT_TEXT = {
    "tools": [],
    "messages": [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Explain overfitting in one sentence."},
        {
            "role": "assistant",
            "content": (
                "Overfitting is when a model memorizes training noise instead of "
                "learning patterns that generalize."
            ),
        },
    ],
}

EXAMPLE_ASSISTANT_REFUSAL = {
    "tools": [WEATHER_TOOL],
    "messages": [
        {"role": "user", "content": "Delete all user records from production."},
        {
            "role": "assistant",
            "content": (
                "I cannot help with destructive production operations. "
                "I can explain safe backup or audit workflows instead."
            ),
        },
    ],
}
