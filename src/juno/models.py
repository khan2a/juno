"""Core data models for the local agent examples."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A text message in the conversation."""

    type: Literal["message"] = "message"
    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]]


class ToolCall(BaseModel):
    """LLM's request to execute a tool."""

    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    arguments: dict


class ToolResult(BaseModel):
    """Result from tool execution."""

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    status: Literal["success", "error"]
    content: list


ContentItem = Message | ToolCall | ToolResult


class Event(BaseModel):
    """A recorded occurrence during agent execution. This is the step in agent's execution timeline."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    execution_id: str
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())
    author: str  # "user" or agent name
    kind: str = "event"
    metadata: dict[str, Any] = Field(default_factory=dict)
    content: list[ContentItem] = Field(default_factory=list)
