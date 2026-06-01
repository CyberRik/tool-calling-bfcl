"""Unified training-example schema (Pydantic).

Every training example, regardless of source, ends up looking like this:

    {
      "tools": [ToolSpec, ...],          # function specs the model may call
      "messages": [Message, ...],        # the conversation
    }

A Message has a role and either content (text) or tool_calls (assistant
calling a function). We follow the OpenAI tool-calling schema because it's
also what Qwen3's chat template natively understands.

Why Pydantic and not pure typed dicts? Because we want validation at the
boundary: a bad example fails noisily here rather than at step 4 of the
trainer with an opaque tensor-shape error.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

Role = Literal["system", "user", "assistant", "tool"]


class FunctionSpec(BaseModel):
    """Schema for a callable function exposed to the model."""

    name: str
    description: str = ""
    # JSON Schema object describing the parameters. Kept as a plain dict so
    # we don't have to redeclare every JSON Schema feature in Pydantic.
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})


class ToolSpec(BaseModel):
    """A tool the model can call. Currently only `function` type is defined."""

    type: Literal["function"] = "function"
    function: FunctionSpec


class FunctionCall(BaseModel):
    """A concrete function invocation emitted by the model."""

    name: str
    # Arguments are stored as a JSON STRING in the OpenAI spec. We keep that
    # convention because the chat template expects it. The validator below
    # makes sure the string is actually valid JSON.
    arguments: str

    @model_validator(mode="after")
    def _arguments_is_json(self) -> "FunctionCall":
        try:
            parsed = json.loads(self.arguments)
        except json.JSONDecodeError as e:
            raise ValueError(f"arguments is not valid JSON: {e.msg}") from e
        if not isinstance(parsed, dict):
            raise ValueError("arguments JSON must be an object")
        return self


class ToolCall(BaseModel):
    """OpenAI-style tool call wrapper."""

    id: str = ""
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(BaseModel):
    """One turn in a conversation.

    Cases (enforced by the validator below):
      - system / user      -> content required, no tool_calls
      - assistant          -> either content OR tool_calls (or both)
      - tool               -> content required, tool_call_id required
    """

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None     # for tool messages: the function name

    @model_validator(mode="after")
    def _role_consistency(self) -> "Message":
        if self.role in ("system", "user"):
            if self.content is None:
                raise ValueError(f"{self.role} messages require content")
            if self.tool_calls:
                raise ValueError(f"{self.role} messages cannot have tool_calls")
        elif self.role == "assistant":
            if self.content is None and not self.tool_calls:
                raise ValueError("assistant messages need content or tool_calls")
        elif self.role == "tool":
            if self.content is None:
                raise ValueError("tool messages require content (the function result)")
            if self.tool_call_id is None:
                raise ValueError("tool messages require tool_call_id")
        return self


class Example(BaseModel):
    """A complete training example: tools available + the conversation."""

    tools: list[ToolSpec] = Field(default_factory=list)
    messages: list[Message]

    @model_validator(mode="after")
    def _at_least_one_assistant_turn(self) -> "Example":
        if not any(m.role == "assistant" for m in self.messages):
            raise ValueError("example must contain at least one assistant turn")
        return self


def validate_example(row: dict) -> Example:
    """Parse + validate a raw row. Re-raises with a useful prefix."""
    try:
        return Example.model_validate(row)
    except ValidationError as e:
        raise ValueError(f"Schema validation failed:\n{e}") from e
