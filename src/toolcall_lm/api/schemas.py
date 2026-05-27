"""Request / response models for the API.

Kept separate so the routes file stays readable. Field names follow the
OpenAI convention where possible.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------- chat completions (OpenAI-shaped) ----------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    tools: list[dict] | None = None
    tool_choice: str | None = None         # accepted but currently ignored
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = ""
    choices: list[ChatChoice]
    usage: ChatUsage


# ---------- /tool-call (our streamlined endpoint) ----------


class ToolCallRequest(BaseModel):
    """Pass a single user query and a tool list; get parsed calls back."""

    query: str
    tools: list[dict]
    system: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class ToolCallItem(BaseModel):
    name: str
    arguments: dict[str, Any]
    valid: bool
    validation_categories: list[str] = Field(default_factory=list)
    validation_messages: list[str] = Field(default_factory=list)


class ToolCallResponse(BaseModel):
    raw_text: str
    tool_calls: list[ToolCallItem]
