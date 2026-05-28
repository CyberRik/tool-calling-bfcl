"""Chat-template rendering helpers.

A single function — `render_prompt` — is all most callers need. It:

  1. Calls `tokenizer.apply_chat_template(messages, tools=...)`.
  2. If the tokenizer's template silently ignores `tools` (rare but
     possible for community templates), falls back to injecting a tool
     description block into the system message via tool_format.py.

`add_generation_prompt=True` is the right setting at INFERENCE; the
template appends the assistant turn-start tokens so the model can begin
generating. For TRAINING examples we set it to False because the assistant
response is already in `messages`.
"""

from __future__ import annotations

from ..data.thought_injection import clone_and_inject_thought
from .tool_format import render_tool_block


def render_prompt(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Apply the chat template and return a single string.

    Args:
        tokenizer: a HF tokenizer with a chat_template set.
        messages: list of {role, content, tool_calls?, tool_call_id?}.
        tools: list of tool specs (OpenAI shape). May be None / empty.
        add_generation_prompt: True at inference, False at training.
    """
    # Inject _thought field into tool schemas (if not already present).
    if tools:
        tools = clone_and_inject_thought(tools)

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError:
        # Some older tokenizers don't accept `tools=`. Fall back to a manual
        # injection: prepend a synthetic system message that describes the
        # tools, then run the template without `tools`.
        if tools:
            tool_block = render_tool_block(tools)
            messages = _prepend_tool_block(messages, tool_block)
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    if _looks_like_template_ignored_tools(text, tools):
        # The template ran but didn't mention any tool name — almost
        # certainly because it ignored `tools=`. Inject manually and retry.
        tool_block = render_tool_block(tools or [])
        text = tokenizer.apply_chat_template(
            _prepend_tool_block(messages, tool_block),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return text


def _prepend_tool_block(messages: list[dict], tool_block: str) -> list[dict]:
    """Return a new messages list with tool descriptions added to system."""
    if messages and messages[0].get("role") == "system":
        out = list(messages)
        out[0] = {
            **out[0],
            "content": f"{out[0].get('content', '')}\n\n{tool_block}".strip(),
        }
        return out
    return [{"role": "system", "content": tool_block}, *messages]


def _looks_like_template_ignored_tools(text: str, tools: list[dict] | None) -> bool:
    """Heuristic: tools were passed but none of their names appear in the text."""
    if not tools:
        return False
    return not any(t["function"]["name"] in text for t in tools)
