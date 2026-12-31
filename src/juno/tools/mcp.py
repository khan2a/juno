"""Helpers for loading MCP server tools into the local agent."""

from __future__ import annotations

from typing import Self

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from juno.tools.base import BaseTool, FunctionTool


def _extract_text_content(result) -> str:
    """Extract plain text from an MCP tool result."""
    return "\n".join(
        item.text
        for item in getattr(result, "content", []) or []
        if getattr(item, "text", None) is not None
    )


def _create_mcp_tool(mcp_tool, connection: dict) -> FunctionTool:
    """Create a FunctionTool that reconnects and calls an MCP tool."""

    async def call_mcp(**kwargs):
        async with (
            stdio_client(StdioServerParameters(**connection)) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool(mcp_tool.name, kwargs)
            if result.isError:
                raise RuntimeError(
                    _extract_text_content(result) or "MCP tool call failed"
                )
            return _extract_text_content(result)

    return FunctionTool(
        func=call_mcp,
        name=mcp_tool.name,
        description=mcp_tool.description,
        tool_definition={
            "type": "function",
            "function": {
                "name": mcp_tool.name,
                "description": mcp_tool.description or "MCP tool",
                "parameters": mcp_tool.inputSchema,
            },
        },
    )


async def load_mcp_tools(connection: dict) -> list[BaseTool]:
    """Load tools from an MCP server and convert them to FunctionTools."""
    tools: list[BaseTool] = []

    async with (
        stdio_client(StdioServerParameters(**connection)) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        mcp_tools = await session.list_tools()

        for mcp_tool in mcp_tools.tools:
            tools.append(_create_mcp_tool(mcp_tool, connection))

    return tools


class MCPToolManager:
    """Keep one MCP process/session alive for an agent run."""

    def __init__(self, connection: dict):
        self.connection = connection
        self._stdio_context = None
        self._session_context = None
        self._session: ClientSession | None = None
        self.tools: list[BaseTool] = []

    async def __aenter__(self) -> Self:
        self._stdio_context = stdio_client(StdioServerParameters(**self.connection))
        read, write = await self._stdio_context.__aenter__()
        self._session_context = ClientSession(read, write)
        self._session = await self._session_context.__aenter__()
        await self._session.initialize()
        catalog = await self._session.list_tools()
        self.tools = [self._bind_tool(tool) for tool in catalog.tools]
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if self._session_context is not None:
                await self._session_context.__aexit__(exc_type, exc_value, traceback)
        finally:
            if self._stdio_context is not None:
                await self._stdio_context.__aexit__(exc_type, exc_value, traceback)
            self._session = None
            self.tools = []

    def _bind_tool(self, mcp_tool) -> FunctionTool:
        async def call_mcp(**kwargs):
            if self._session is None:
                raise RuntimeError("MCPToolManager is not running")
            result = await self._session.call_tool(mcp_tool.name, kwargs)
            if result.isError:
                raise RuntimeError(
                    _extract_text_content(result) or "MCP tool call failed"
                )
            return _extract_text_content(result)

        return FunctionTool(
            func=call_mcp,
            name=mcp_tool.name,
            description=mcp_tool.description,
            tool_definition={
                "type": "function",
                "function": {
                    "name": mcp_tool.name,
                    "description": mcp_tool.description or "MCP tool",
                    "parameters": mcp_tool.inputSchema,
                },
            },
        )
