"""Inference layer.

The InferenceEngine is the single object both the CLI and the FastAPI
server use. It loads the model once and exposes:
  - `chat(messages, tools=...)` for a non-streaming response
  - `chat_stream(...)` for an SSE-friendly token stream
  - `parse_tool_calls(text)` to convert raw text into structured calls
"""
