"""FastAPI server exposing chat + tool-call endpoints.

The endpoints are intentionally close to (but not identical to) OpenAI's
shape — close enough that any client speaking OpenAI's chat-completions
API can point at us with minor adjustments, but we don't pretend to be a
full drop-in replacement (no logprobs, no embeddings, no fine-tunes API).

Endpoints:
  GET  /health         liveness probe
  GET  /v1/models      lists the loaded model id
  POST /v1/chat/completions
                       OpenAI-shaped chat. tools[] supported.
  POST /tool-call      streamlined: returns parsed tool calls directly.
"""
