"""Efficient tool lookup and execution policy."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from time import monotonic
from typing import Any

from juno.context import ExecutionContext
from juno.tools.base import BaseTool


@dataclass(frozen=True)
class ToolPolicy:
    """Runtime controls for a registered tool."""

    timeout_seconds: float | None = 30
    cache_ttl_seconds: float = 0
    invalidates: tuple[str, ...] = ()


class ToolRegistry:
    """Registry with duplicate validation, timeout, and opt-in result caching."""

    def __init__(
        self, tools: list[BaseTool], policies: dict[str, ToolPolicy] | None = None
    ):
        self._tools: dict[str, BaseTool] = {}
        self._policies = policies or {}
        self._cache: dict[str, tuple[float, Any]] = {}
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    @property
    def tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    async def execute(
        self,
        name: str,
        context: ExecutionContext,
        arguments: dict[str, Any],
    ) -> Any:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Tool '{name}' not found")

        policy = self._policies.get(name, ToolPolicy())
        key = self._cache_key(name, arguments)
        if policy.cache_ttl_seconds > 0:
            cached = self._cache.get(key)
            if cached is not None and cached[0] > monotonic():
                return cached[1]

            existing = self._inflight.get(key)
            if existing is not None:
                return await existing

        task = asyncio.create_task(tool(context, **arguments))
        if policy.cache_ttl_seconds > 0:
            self._inflight[key] = task
        try:
            if policy.timeout_seconds is None:
                result = await task
            else:
                result = await asyncio.wait_for(task, policy.timeout_seconds)
        finally:
            self._inflight.pop(key, None)

        if policy.cache_ttl_seconds > 0:
            self._cache[key] = (
                monotonic() + policy.cache_ttl_seconds,
                result,
            )
        for invalidated in policy.invalidates:
            prefix = f"{invalidated}:"
            for cache_key in [
                cached for cached in self._cache if cached.startswith(prefix)
            ]:
                self._cache.pop(cache_key, None)
        return result

    @staticmethod
    def _cache_key(name: str, arguments: dict[str, Any]) -> str:
        encoded = json.dumps(arguments, sort_keys=True, default=repr).encode()
        return f"{name}:{hashlib.sha256(encoded).hexdigest()}"
