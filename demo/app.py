"""Scoped tool-calling demo UI for the ToolCallLM model (exp3).

A small Gradio chat app that points the OpenAI client at our local vLLM server
and runs the tool-calling loop, rendering every tool call **visibly** so the
audience sees the model "calling APIs". Designed for single-shot / parallel
tool tasks (the model's strength) — not long agent loops.

Run order:
  1. ./demo/serve_demo.sh                 # serves exp3 on :8765 (needs GPU free)
  2. .venv/bin/python demo/app.py         # opens the UI (needs `pip install gradio`)

Env:
  BASE_URL   default http://127.0.0.1:8765/v1
  MODEL      default exp3
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gradio as gr
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools import TOOLS, dispatch  # noqa: E402

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8765/v1")
MODEL = os.environ.get("MODEL", "exp3")
MAX_TOOL_ROUNDS = 4

client = OpenAI(base_url=BASE_URL, api_key="dummy")

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. When a request needs a "
    "tool, call it directly — you may issue several tool calls in parallel when "
    "the request has independent parts. Do not narrate or describe the call; just "
    "call it. After tools return, give a short, friendly answer using the results."
)


def _fmt_args(arguments) -> str:
    try:
        d = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        return ", ".join(f"{k}={v!r}" for k, v in d.items())
    except Exception:
        return str(arguments)


def respond(user_msg: str, display: list, convo: list):
    """Generator: drives one user turn, yielding the chat as tool calls resolve."""
    user_msg = (user_msg or "").strip()
    display = list(display or [])   # Chatbot value can be None on first turn
    if not user_msg:
        yield display, convo, ""
        return

    if not convo:
        convo = [{"role": "system", "content": SYSTEM_PROMPT}]
    convo.append({"role": "user", "content": user_msg})
    display = display + [{"role": "user", "content": user_msg}]
    yield display, convo, ""

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=convo, tools=TOOLS,
                tool_choice="auto", temperature=0.0,
            )
        except Exception as e:  # noqa: BLE001
            display = display + [{"role": "assistant",
                                  "content": f"⚠️ server error: {e}"}]
            yield display, convo, ""
            return

        msg = resp.choices[0].message
        entry = {"role": "assistant", "content": msg.content or None}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        convo.append(entry)

        if not msg.tool_calls:
            display = display + [{"role": "assistant",
                                  "content": msg.content or "(no response)"}]
            yield display, convo, ""
            return

        # Render + execute each tool call (handles parallel calls in one turn).
        for tc in msg.tool_calls:
            name, args = tc.function.name, tc.function.arguments
            display = display + [{"role": "assistant",
                                  "content": f"🔧 `{name}({_fmt_args(args)})`"}]
            yield display, convo, ""
            result = dispatch(name, args)
            convo.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            display = display + [{"role": "assistant", "content": f"↳ {result}"}]
            yield display, convo, ""
        # loop back so the model can answer using the tool results

    display = display + [{"role": "assistant",
                          "content": "⚠️ stopped after max tool rounds."}]
    yield display, convo, ""


EXAMPLES = [
    "What's the weather in Tokyo right now?",
    "Compare the weather in Tokyo, Paris, and New York.",
    "How much is 500 USD in JPY and EUR?",
    "Find a good sushi spot in Shibuya and save the top pick to plan.txt.",
    "Email the team at team@toolcalllm.ai that the demo is ready.",
]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="ToolCallLM — Tool-Calling Demo", fill_height=True) as ui:
        gr.Markdown(f"## 🛠️ ToolCallLM live demo — `{MODEL}`\n"
                    "Ask in natural language; watch the model call real tools.")
        chatbot = gr.Chatbot(value=[], type="messages", height=460, show_label=False)
        convo = gr.State([])
        with gr.Row():
            box = gr.Textbox(placeholder="Ask something that needs a tool…",
                             scale=8, show_label=False, autofocus=True)
            send = gr.Button("Send", variant="primary", scale=1)
        gr.Examples(EXAMPLES, inputs=box, label="Try one (showcases single + parallel calls)")
        clear = gr.Button("Clear")

        send.click(respond, [box, chatbot, convo], [chatbot, convo, box])
        box.submit(respond, [box, chatbot, convo], [chatbot, convo, box])
        clear.click(lambda: ([], [], ""), None, [chatbot, convo, box])
    return ui


if __name__ == "__main__":
    # Bind to localhost by default; set UI_HOST=0.0.0.0 only when you knowingly
    # want it reachable from the network (the create_file tool writes files).
    build_ui().launch(
        server_name=os.environ.get("UI_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("UI_PORT", 7860)),
    )
