"""LLM communication layer for agents framework."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from litellm import acompletion
from pydantic import BaseModel, Field

from juno.models import ContentItem, Message, ToolCall, ToolResult
from juno.tools.base import BaseTool

logger = logging.getLogger(__name__)


class LlmRequest(BaseModel):
    """Request object for LLM calls."""

    model_config = {"arbitrary_types_allowed": True}

    instructions: list[str] = Field(default_factory=list)
    contents: list[ContentItem] = Field(default_factory=list)
    tools: list[BaseTool] = Field(default_factory=list)
    tool_choice: str | None = None
    model_id: str | None = None

    def append_instructions(self, text: str) -> None:
        """Append a single instruction string to the instructions list."""
        self.instructions.append(text)


class LlmResponse(BaseModel):
    """Response object from LLM calls."""

    content: list[ContentItem] = Field(default_factory=list)
    error_message: str | None = None
    usage_metadata: dict[str, Any] = Field(default_factory=dict)
    latency_seconds: float | None = None


def build_messages(request: LlmRequest) -> list[dict]:
    """Convert LlmRequest to API message format."""
    messages = []
    unresolved_tool_call_ids: set[str] = set()

    for instruction in request.instructions:
        messages.append({"role": "system", "content": instruction})

    for item in request.contents:
        if isinstance(item, Message):
            messages.append({"role": item.role, "content": item.content})

        elif isinstance(item, ToolCall):
            tool_call_dict = {
                "id": item.tool_call_id,
                "type": "function",
                "function": {
                    "name": item.name,
                    "arguments": json.dumps(item.arguments),
                },
            }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(tool_call_dict)
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call_dict],
                    }
                )
            unresolved_tool_call_ids.add(item.tool_call_id)

        elif isinstance(item, ToolResult):
            if item.tool_call_id not in unresolved_tool_call_ids:
                logger.warning(
                    "Skipping orphan tool result: %s (%s)",
                    item.tool_call_id,
                    item.name,
                )
                continue
            unresolved_tool_call_ids.remove(item.tool_call_id)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": str(item.content[0]) if item.content else "",
                }
            )

    return messages


class LlmClient:
    """Client for LLM API calls using LiteLLM."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config

    async def close(self) -> None:
        """Drain LiteLLM's asynchronous logging callbacks for clean shutdown."""
        try:
            from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
        except ImportError:
            return
        await GLOBAL_LOGGING_WORKER.flush()
        await GLOBAL_LOGGING_WORKER.stop()

    async def generate(self, request: LlmRequest) -> LlmResponse:
        """Generate a response from the LLM."""
        started_at = time.perf_counter()
        try:
            messages = build_messages(request)
            tools = (
                [t.tool_definition for t in request.tools] if request.tools else None
            )
            logger.debug(
                "llm_request model=%s messages=%d tools=%d",
                self.model,
                len(messages),
                len(tools or []),
            )

            response = await acompletion(
                model=self.model,
                messages=messages,
                tools=tools,
                **({"tool_choice": request.tool_choice} if request.tool_choice else {}),
                **self.config,
            )

            parsed = self._parse_response(response)
            parsed.latency_seconds = time.perf_counter() - started_at
            logger.debug(
                "llm_response model=%s content_items=%d usage=%s",
                self.model,
                len(parsed.content),
                parsed.usage_metadata,
            )
            return parsed
        except Exception as e:
            logger.exception("LLM request failed for model=%s", self.model)
            return LlmResponse(
                error_message=str(e),
                latency_seconds=time.perf_counter() - started_at,
            )

    async def generate_stream(
        self,
        request: LlmRequest,
        *,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LlmResponse:
        """Generate a response while streaming assistant text deltas."""
        started_at = time.perf_counter()
        try:
            messages = build_messages(request)
            tools = (
                [t.tool_definition for t in request.tools] if request.tools else None
            )
            logger.debug(
                "llm_stream_request model=%s messages=%d tools=%d",
                self.model,
                len(messages),
                len(tools or []),
            )

            stream = await acompletion(
                model=self.model,
                messages=messages,
                tools=tools,
                stream=True,
                **({"tool_choice": request.tool_choice} if request.tool_choice else {}),
                **self.config,
            )

            content_parts: list[str] = []
            tool_calls: dict[int, dict[str, Any]] = {}
            usage_metadata: dict[str, Any] = {}
            model_name = self.model

            async for chunk in stream:
                model_name = getattr(chunk, "model", model_name)
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                    output_tokens = getattr(usage, "completion_tokens", 0) or 0
                    usage_metadata = {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "model": model_name,
                    }

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue

                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(text)
                    if on_text_delta is not None:
                        on_text_delta(text)

                for tc in getattr(delta, "tool_calls", None) or []:
                    index = getattr(tc, "index", 0) or 0
                    entry = tool_calls.setdefault(
                        index,
                        {
                            "id": "",
                            "name": "",
                            "arguments": "",
                        },
                    )
                    tc_id = getattr(tc, "id", None)
                    if tc_id:
                        entry["id"] = tc_id
                    function = getattr(tc, "function", None)
                    if function is not None:
                        name = getattr(function, "name", None)
                        if name:
                            entry["name"] = name
                        arguments = getattr(function, "arguments", None)
                        if arguments:
                            entry["arguments"] += arguments

            content_items: list[ContentItem] = []
            full_text = "".join(content_parts)
            if full_text:
                content_items.append(Message(role="assistant", content=full_text))

            for entry in tool_calls.values():
                raw_arguments = entry["arguments"] or "{}"
                try:
                    parsed_arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    parsed_arguments = {}
                content_items.append(
                    ToolCall(
                        tool_call_id=entry["id"] or f"call-{len(content_items)}",
                        name=entry["name"],
                        arguments=parsed_arguments,
                    )
                )

            return LlmResponse(
                content=content_items,
                usage_metadata=usage_metadata
                or {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "model": model_name,
                },
                latency_seconds=time.perf_counter() - started_at,
            )
        except Exception as e:
            logger.exception("LLM streaming request failed for model=%s", self.model)
            return LlmResponse(
                error_message=str(e),
                latency_seconds=time.perf_counter() - started_at,
            )

    async def ask(
        self,
        prompt: str,
        response_format: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        """Convenience method for one-shot prompts with optional structured output."""
        if response_format is not None:
            schema_text = json.dumps(response_format.model_json_schema())
            instruction = (
                f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                f"{schema_text}"
            )
        else:
            instruction = prompt

        request = LlmRequest(
            model_id=self.model,
            instructions=[instruction],
            contents=[Message(role="user", content="Please respond.")],
        )
        response = await self.generate(request)
        if response.error_message:
            raise RuntimeError(f"LLM request failed: {response.error_message}")

        text = ""
        for item in response.content:
            if isinstance(item, Message):
                text = (
                    item.content if isinstance(item.content, str) else str(item.content)
                )
                break

        if response_format is None:
            return text

        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].lstrip()
        return response_format.model_validate_json(cleaned.strip())

    def _build_messages(self, request: LlmRequest) -> list[dict]:
        """Backwards-compatible thin wrapper around module-level build_messages."""
        return build_messages(request)

    def _parse_response(self, response) -> LlmResponse:
        """Convert API response to LlmResponse."""
        choice = response.choices[0]
        content_items = []

        if choice.message.content:
            content_items.append(
                Message(
                    role="assistant",
                    content=choice.message.content,
                )
            )

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_items.append(
                    ToolCall(
                        tool_call_id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        hidden_params = getattr(response, "_hidden_params", {}) or {}
        model = getattr(response, "model", self.model)
        return LlmResponse(
            content=content_items,
            usage_metadata={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "model": model,
                "cost": hidden_params.get("response_cost"),
            },
        )
