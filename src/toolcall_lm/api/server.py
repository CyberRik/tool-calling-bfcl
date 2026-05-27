"""FastAPI app factory.

Usage:
    from toolcall_lm.api.server import create_app
    app = create_app(cfg)
    uvicorn.run(app, host=..., port=...)

The factory holds a single InferenceEngine; FastAPI workers all share it
via the closure. This is intentional — multiple worker processes would
each load their own copy of the model.
"""

from __future__ import annotations

import json
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from ..inference.engine import InferenceEngine
from ..utils.config import DotDict
from ..utils.logging import get_logger
from .schemas import (
    ChatChoice,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatUsage,
    ToolCallItem,
    ToolCallRequest,
    ToolCallResponse,
)

log = get_logger(__name__)


def create_app(cfg: DotDict) -> FastAPI:
    """Build the FastAPI app with the engine pre-loaded."""
    app = FastAPI(title="ToolCallLM", version="0.1.0")
    engine = InferenceEngine(cfg)

    if cfg.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.api.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # ---------- /health ----------
    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": cfg.model.name,
                "adapter": cfg.inference.adapter_path}

    @app.get("/v1/models")
    def list_models() -> dict:
        return {"object": "list", "data": [
            {"id": cfg.model.name, "object": "model", "owned_by": "local"}
        ]}

    # ---------- /v1/chat/completions ----------
    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        messages = [m.model_dump(exclude_none=True) for m in req.messages]
        if req.stream and cfg.api.enable_streaming:
            return EventSourceResponse(
                _stream_chat(engine, messages, req, cfg.model.name)
            )
        try:
            result = engine.chat(
                messages,
                tools=req.tools,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
            )
        except Exception as e:
            log.exception("Generation failed")
            raise HTTPException(status_code=500, detail=str(e)) from e

        # If we parsed any tool calls, expose them in the OpenAI shape too.
        tool_calls = None
        if result.tool_calls:
            tool_calls = []
            for i, c in enumerate(result.tool_calls):
                if c.parsed is None:
                    continue
                tool_calls.append({
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": c.parsed["name"],
                        "arguments": json.dumps(c.parsed["arguments"]),
                    },
                })

        message = ChatMessage(
            role="assistant",
            content=result.text if not tool_calls else None,
            tool_calls=tool_calls,
        )
        return ChatResponse(
            model=req.model or cfg.model.name,
            choices=[ChatChoice(message=message,
                                finish_reason="tool_calls" if tool_calls else "stop")],
            usage=ChatUsage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
        )

    # ---------- /tool-call ----------
    @app.post("/tool-call", response_model=ToolCallResponse)
    async def tool_call(req: ToolCallRequest) -> ToolCallResponse:
        messages: list[dict] = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.query})

        result = engine.chat(
            messages,
            tools=req.tools,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        items: list[ToolCallItem] = []
        for c, v in zip(result.tool_calls, result.validations):
            if c.parsed is None:
                items.append(ToolCallItem(
                    name="<unparseable>", arguments={}, valid=False,
                    validation_categories=v.categories,
                    validation_messages=v.messages,
                ))
                continue
            items.append(ToolCallItem(
                name=c.parsed["name"],
                arguments=c.parsed["arguments"],
                valid=v.valid,
                validation_categories=v.categories,
                validation_messages=v.messages,
            ))
        return ToolCallResponse(raw_text=result.text, tool_calls=items)

    return app


async def _stream_chat(
    engine: InferenceEngine,
    messages: list[dict],
    req: ChatRequest,
    model_id: str,
) -> AsyncIterator[dict]:
    """Yield SSE events shaped like OpenAI's streaming chat completions."""
    completion_id = f"chatcmpl-{int(__import__('time').time()*1000)}"
    for chunk in engine.chat_stream(
        messages,
        tools=req.tools,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
    ):
        yield {
            "event": "message",
            "data": json.dumps({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {"content": chunk},
                    "finish_reason": None,
                }],
            }),
        }
    yield {"event": "message", "data": "[DONE]"}
