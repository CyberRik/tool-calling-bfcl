"""Generator: Inject random tool schemas into general chat data.

This implements the 'Injection Trick' to create robust negative examples.
It takes a conversational dataset (where the output is ALWAYS natural language)
and slaps random tool definitions onto the system prompt.

This teaches the model: 'Even if I see tools, I only use them if needed.'
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import typer
from rich.console import Console

from toolcall_lm.utils.config import resolve_path

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

@app.command()
def main(
    chat_path: str = typer.Option("./data/train/raw_disabled/toy.jsonl", "--chat-input"),
    tools_path: str = typer.Option("./data/xlam/raw/xlam-function-calling-60k.jsonl", "--tools-source"),
    output_path: str = typer.Option("./data/train/raw/negative_constraints.jsonl", "--output"),
    n_examples: int = typer.Option(2000, "--count", "-n"),
    seed: int = typer.Option(42, "--seed"),
):
    """Generate negative constraint data by injecting irrelevant tools into chat."""
    chat_file = resolve_path(chat_path)
    tools_file = resolve_path(tools_path)
    output_file = resolve_path(output_path)
    
    if not chat_file.exists():
        console.print(f"[yellow]Warning: Chat input not found {chat_file}. Using empty list.[/yellow]")
        chat_lines = []
    else:
        with open(chat_file, "r") as f:
            chat_lines = f.readlines()

    if not tools_file.exists():
        console.print(f"[red]Error: Tools source not found at {tools_file}[/red]")
        raise typer.Exit(code=1)

    with open(tools_file, "r") as f:
        tool_source_lines = f.readlines()

    random.seed(seed)
    
    # Extract pool of tools from xLAM
    tool_pool = []
    for line in tool_source_lines[:5000]: # Sample from first 5k for speed
        try:
            row = json.loads(line)
            tools = row.get("tools", [])
            if isinstance(tools, str): tools = json.loads(tools)
            tool_pool.extend(tools)
        except:
            pass
    
    if not tool_pool:
        console.print("[red]Error: Could not extract any tools from source.[/red]")
        raise typer.Exit(code=1)

    # Generate negatives
    results = []
    source_pool = chat_lines if chat_lines else [{"messages": [{"role": "user", "content": "Tell me a joke."}, {"role": "assistant", "content": "Why did the chicken cross the road?"}]}]
    
    for i in range(n_examples):
        # Pick a random chat example
        chat_ex = random.choice(source_pool)
        if isinstance(chat_ex, str):
            try: chat_ex = json.loads(chat_ex)
            except: continue
            
        # Pick 2-5 random irrelevant tools
        sampled_tools = random.sample(tool_pool, random.randint(2, 5))
        
        # Construct the negative example
        # We preserve the original chat, but add the 'tools' key.
        # This forces the model to ignore them because the assistant reply is already conversational.
        new_ex = {
            "tools": sampled_tools,
            "messages": chat_ex.get("messages", chat_ex.get("conversations", []))
        }
        results.append(json.dumps(new_ex))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        for r in results:
            f.write(r + "\n")

    console.print(f"[bold green]Generated {len(results)} negative constraint examples at {output_file}[/bold green]")

if __name__ == "__main__":
    sys.exit(app())
