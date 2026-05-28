from __future__ import annotations

import random

from toolcall_lm.data.schema_jitter import (
    apply_schema_jitter_to_messages,
    is_negative_constraint_candidate,
    render_tools_json_schema,
    render_tools_python_signature,
)


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather information.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "Name of the city."},
                        "units": {
                            "type": "string",
                            "description": "Temperature units.",
                            "enum": ["celsius", "fahrenheit"],
                            "default": "celsius",
                        },
                    },
                    "required": ["city"],
                },
            },
        }
    ]


def test_schema_rendering_deterministic():
    t = _tools()
    j1 = render_tools_json_schema(t)
    j2 = render_tools_json_schema(t)
    p1 = render_tools_python_signature(t)
    p2 = render_tools_python_signature(t)
    assert j1 == j2
    assert p1 == p2


def test_python_signature_semantics_present():
    p = render_tools_python_signature(_tools())
    assert "def get_weather(" in p
    assert "city: str" in p
    assert "units: Literal['celsius', 'fahrenheit'] = 'celsius'" in p
    assert "Get current weather information." in p
    assert "Name of the city." in p


def test_jitter_deterministic_under_seed():
    msgs = [{"role": "user", "content": "weather in delhi"}]
    t = _tools()
    rng1 = random.Random(42)
    rng2 = random.Random(42)
    seq1 = []
    seq2 = []
    for _ in range(10):
        m1, tools1, fmt1 = apply_schema_jitter_to_messages(
            msgs, t, use_python_signature=(rng1.random() < 0.5)
        )
        m2, tools2, fmt2 = apply_schema_jitter_to_messages(
            msgs, t, use_python_signature=(rng2.random() < 0.5)
        )
        seq1.append((fmt1, len(m1), tools1 is None))
        seq2.append((fmt2, len(m2), tools2 is None))
    assert seq1 == seq2


def test_negative_constraint_detection():
    messages = [{"role": "user", "content": "How do stocks work?"}]
    neg = is_negative_constraint_candidate(messages, _tools())
    assert neg is not None
    assert neg.reason == "conceptual_general_query"

    actionable = [{"role": "user", "content": "Book a hotel in Tokyo"}]
    neg2 = is_negative_constraint_candidate(actionable, _tools())
    assert neg2 is None
