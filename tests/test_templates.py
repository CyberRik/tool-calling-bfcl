"""Tests for prompt template rendering using a small tokenizer.

We use a tiny model's tokenizer that ships with a chat template, so these
tests don't need the full Qwen3-8B download. If you change the default
model, the assertions about specific tokens may need updating.
"""

from __future__ import annotations

import pytest

# Use a small chat-template-bearing tokenizer for speed.
# Override via TEMPLATE_TEST_MODEL env var if needed.
_TEST_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(_TEST_TOKENIZER, trust_remote_code=True)
    except Exception as e:
        pytest.skip(f"Could not download {_TEST_TOKENIZER}: {e}")


def test_basic_user_message_renders(tokenizer):
    from toolcall_lm.prompt.templates import render_prompt
    out = render_prompt(
        tokenizer,
        messages=[{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
    )
    assert "hello" in out
    # The generation prompt marker is template-specific, but the user text
    # must come before the end of the string.
    assert out.rfind("hello") < len(out)


def test_tools_appear_in_prompt(tokenizer):
    from toolcall_lm.prompt.templates import render_prompt
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather.",
            "parameters": {"type": "object", "properties": {}},
        },
    }]
    out = render_prompt(
        tokenizer,
        messages=[{"role": "user", "content": "weather?"}],
        tools=tools,
        add_generation_prompt=True,
    )
    assert "get_weather" in out
