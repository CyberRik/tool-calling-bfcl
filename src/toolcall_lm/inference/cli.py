"""Interactive REPL + batch test prompts for the inference engine.

Two modes:
  - interactive: type a message, get a response, repeat.
  - batch:       runs a small set of canned prompts and prints both raw
                 text and parsed tool calls.

The batch mode is what you should use after training to sanity-check that
the adapter is actually loaded (the raw output should mention tool names
and follow the tool-call schema).
"""

from __future__ import annotations

import json
from dataclasses import asdict

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from .engine import InferenceEngine

console = Console()


# A tiny canned tool spec + prompt list used by `mode=batch`. Keep it small
# so the test completes in a minute or two even on cold cache.
_BATCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]

_BATCH_PROMPTS = [
    "What's the weather like in Mumbai? Use celsius.",
    "Email alice@example.com with subject 'Hello' and body 'How are you?'",
    "What's 2 + 2?",                  # should NOT trigger a tool call
]


def run_batch(engine: InferenceEngine) -> None:
    """Run the canned prompts and pretty-print results."""
    for i, user in enumerate(_BATCH_PROMPTS):
        console.rule(f"[bold]Prompt {i+1}[/bold]: {user}")
        messages = [{"role": "user", "content": user}]
        result = engine.chat(messages, tools=_BATCH_TOOLS)
        console.print(Panel(result.text or "(empty)", title="raw output",
                            border_style="green"))
        if result.tool_calls:
            payload = [
                {"parsed": c.parsed, "validation_categories": v.categories,
                 "validation_messages": v.messages}
                for c, v in zip(result.tool_calls, result.validations)
            ]
            console.print(Panel(
                Syntax(json.dumps(payload, indent=2), "json"),
                title="parsed tool calls", border_style="cyan",
            ))


def run_interactive(engine: InferenceEngine) -> None:
    """Simple REPL: each line is a new user turn; conversation is preserved."""
    console.print("[bold cyan]Interactive mode[/bold cyan] (Ctrl+D to exit)")
    console.print("Tools: " + ", ".join(t["function"]["name"] for t in _BATCH_TOOLS))
    messages: list[dict] = []
    while True:
        try:
            user = console.input("\n[bold]you[/bold]> ")
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye.")
            return
        if not user.strip():
            continue
        messages.append({"role": "user", "content": user})
        result = engine.chat(messages, tools=_BATCH_TOOLS)
        console.print(f"\n[bold]assistant[/bold]> {result.text}")
        # Add the assistant turn so multi-turn context is preserved.
        messages.append({"role": "assistant", "content": result.text})
