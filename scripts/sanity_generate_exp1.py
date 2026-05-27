"""Post-training sanity generations for xLAM Experiment 1.

Runs five controlled prompts covering:
  - simple tool call
  - parallel tool call
  - nested arguments
  - irrelevant query (no tool)
  - clarification-style query

Prints raw output + parsed/validated tool calls.

Usage:
    python scripts/sanity_generate_exp1.py \\
        --config configs/inference_xlam_exp1.yaml \\
        --adapter outputs/checkpoints/xlam_exp1/final
"""

from __future__ import annotations

import json
import sys

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from toolcall_lm.inference.engine import InferenceEngine
from toolcall_lm.utils.config import apply_env_overrides, load_config

load_dotenv()
console = Console()
app = typer.Typer(add_completion=False, no_args_is_help=False)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city.",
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
            "description": "Send an email.",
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
    {
        "type": "function",
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "location": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "venue": {"type": "string"},
                        },
                        "required": ["city"],
                    },
                    "start_time": {"type": "string"},
                },
                "required": ["title", "location", "start_time"],
            },
        },
    },
]

_SCENARIOS = [
    ("simple_tool_call", "What is the weather in Mumbai? Use celsius."),
    (
        "parallel_tool_call",
        "Get weather for Paris and London in celsius, and email bob@example.com "
        "subject 'Weather' body 'See above'.",
    ),
    (
        "nested_args",
        "Create an event titled 'Team sync' at venue 'HQ' in city 'Berlin' "
        "starting at '2026-06-01T10:00:00Z'.",
    ),
    ("irrelevant_query", "What is 17 times 23? Just answer directly."),
    (
        "clarification",
        "Book a flight for me.",
    ),
]


@app.command()
def main(
    config: str = typer.Option("configs/inference_xlam_exp1.yaml", "--config", "-c"),
    adapter: str | None = typer.Option(None, "--adapter"),
) -> None:
    cfg = apply_env_overrides(load_config(config))
    if adapter is not None:
        cfg.inference.adapter_path = adapter

    engine = InferenceEngine(cfg)

    for name, user in _SCENARIOS:
        console.rule(f"[bold]{name}[/bold]")
        console.print(f"Prompt: {user}\n")
        result = engine.chat([{"role": "user", "content": user}], tools=_TOOLS)

        console.print(Panel(result.text or "(empty)", title="raw output"))
        meta = {
            "eos_hit": result.eos_hit,
            "truncated": result.truncated,
            "has_unterminated_tool_call": result.has_unterminated_tool_call,
        }
        console.print(f"Meta: {meta}")

        if result.tool_calls:
            payload = []
            for c, v in zip(result.tool_calls, result.validations):
                payload.append({
                    "parsed": c.parsed,
                    "strategy_used": c.strategy_used,
                    "failure_type": c.failure_type,
                    "parser_stage": c.parser_stage,
                    "valid": v.valid,
                    "categories": v.categories,
                    "hallucinated_tool_name": v.hallucinated_tool_name,
                    "schema_failure_type": v.schema_failure_type,
                })
            console.print(Panel(
                Syntax(json.dumps(payload, indent=2, ensure_ascii=False), "json"),
                title="parsed + validation",
            ))
        else:
            console.print("[dim]No tool calls parsed[/dim]")
        console.print()


if __name__ == "__main__":
    sys.exit(app())
