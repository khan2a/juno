"""
Main agent implementation that performs tool-calling with a ReAct loop.
It also has context management, tool policy enforcement, and supports parallel tool calls.
Designed for flexibility and extensibility in complex agent workflows.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Callable
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from juno.context import AgentResult, ExecutionContext
from juno.llm import LlmClient, LlmRequest, LlmResponse
from juno.models import Event, Message, ToolCall, ToolResult
from juno.specialization import infer_specialization, specialization_instruction
from juno.tools.base import BaseTool, FunctionTool
from juno.tools.helpers import format_tool_definition
from juno.tools.registry import ToolPolicy, ToolRegistry

logger = logging.getLogger(__name__)


class Agent:
    """Tool-calling agent with ReAct loop."""

    def __init__(
        self,
        model: LlmClient,
        tools: list[BaseTool] | None = None,
        instructions: str = "",
        max_steps: int = 10,
        name: str = "agent",
        description: str = "",
        output_type: type[BaseModel] | None = None,
        callbacks: list[Any] | None = None,
        session_store: Any | None = None,
        retriever: Any | Callable[[str], Any] | None = None,
        parallel_tool_calls: bool = True,
        tool_policies: dict[str, ToolPolicy] | None = None,
        context_optimizer: Any | None = None,
        context_token_budget: int | None = None,
    ):
        self.model = model
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.description = description
        self.output_type = output_type
        self.output_tool_name: str | None = None
        self.callbacks = callbacks or []
        self.session_store = session_store
        self.retriever = retriever
        self.parallel_tool_calls = parallel_tool_calls
        self.context_optimizer = context_optimizer
        self.context_token_budget = context_token_budget
        self.tools = self._setup_tools(tools or [])
        self.registry = ToolRegistry(self.tools, tool_policies)

    # ------------------------------------------------------------------ #
    # Core loop
    # ------------------------------------------------------------------ #

    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        verbose: bool = False,
        session_id: str | None = None,
        image_urls: list[str] | None = None,
    ) -> AgentResult:
        """Execute the agent."""
        resolved_session_id = session_id or (context.session_id if context else None)
        if context is None:
            context = self._load_context(resolved_session_id)
            if context is None:
                context = ExecutionContext(session_id=resolved_session_id)
        elif resolved_session_id:
            context.session_id = resolved_session_id

        if user_input:
            context.final_result = None
            context.current_step = 0
            user_event = Event(
                execution_id=context.execution_id,
                author="user",
                kind="input",
                content=[self._user_message(user_input, image_urls)],
            )
            context.add_event(user_event)
            self._update_user_profile(context, user_input)
            self._update_specialization_mode(context, user_input)
            await self._retrieve_knowledge(context, user_input)

        context.status = "running"
        started_at = perf_counter()
        await self._notify("on_run_start", context)

        try:
            while not context.final_result and context.current_step < self.max_steps:
                await self.step(context, verbose=verbose)

                if context.events:
                    last_event = context.events[-1]
                    if self._is_final_response(last_event):
                        context.final_result = self._extract_final_result(last_event)

            context.status = (
                "completed" if context.final_result is not None else "max_steps"
            )
            result = AgentResult(
                output=context.final_result,
                context=context,
                status=context.status,
            )
            await self._notify("on_run_complete", result, perf_counter() - started_at)
            return result
        except Exception as error:
            context.status = "error"
            context.touch()
            await self._notify(
                "on_run_error", context, error, perf_counter() - started_at
            )
            raise
        finally:
            self._save_context(context)

    async def run_stream(
        self,
        user_input: str,
        *,
        context: ExecutionContext | None = None,
        session_id: str | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        image_urls: list[str] | None = None,
    ) -> AgentResult:
        """Execute the agent while streaming assistant text deltas."""
        resolved_session_id = session_id or (context.session_id if context else None)
        if context is None:
            context = self._load_context(resolved_session_id)
            if context is None:
                context = ExecutionContext(session_id=resolved_session_id)
        elif resolved_session_id:
            context.session_id = resolved_session_id

        context.final_result = None
        context.current_step = 0
        user_event = Event(
            execution_id=context.execution_id,
            author="user",
            kind="input",
            content=[self._user_message(user_input, image_urls)],
        )
        context.add_event(user_event)
        self._update_user_profile(context, user_input)
        self._update_specialization_mode(context, user_input)
        await self._retrieve_knowledge(context, user_input)

        context.status = "running"
        started_at = perf_counter()
        await self._notify("on_run_start", context)

        try:
            while not context.final_result and context.current_step < self.max_steps:
                await self.step(context, on_text_delta=on_text_delta)

                if context.events:
                    last_event = context.events[-1]
                    if self._is_final_response(last_event):
                        context.final_result = self._extract_final_result(last_event)

            context.status = (
                "completed" if context.final_result is not None else "max_steps"
            )
            result = AgentResult(
                output=context.final_result,
                context=context,
                status=context.status,
            )
            await self._notify("on_run_complete", result, perf_counter() - started_at)
            return result
        except Exception as error:
            context.status = "error"
            context.touch()
            await self._notify(
                "on_run_error", context, error, perf_counter() - started_at
            )
            raise
        finally:
            self._save_context(context)

    async def step(
        self,
        context: ExecutionContext,
        verbose: bool = False,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> None:
        """Perform one think-act cycle."""
        llm_request = self._prepare_llm_request(context)
        for tool in self.tools:
            await tool.process_llm_request(context, llm_request)

        await self._notify("on_llm_request", context, llm_request)
        started_at = perf_counter()
        llm_response = await self.think(llm_request, on_text_delta=on_text_delta)
        await self._notify(
            "on_llm_response",
            context,
            llm_response,
            perf_counter() - started_at,
        )

        if verbose:
            self._log_response(llm_response)

        response_event = Event(
            execution_id=context.execution_id,
            author=self.name,
            kind="think",
            content=llm_response.content,
        )
        context.add_event(response_event)
        await self._notify("on_event", context, response_event)

        tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
        if tool_calls:
            await self.act(context, tool_calls)

        context.increment_step()

    async def think(
        self,
        llm_request: LlmRequest,
        *,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LlmResponse:
        """Call the LLM to decide the next action."""
        if on_text_delta is not None and hasattr(self.model, "generate_stream"):
            response = await self.model.generate_stream(
                llm_request,
                on_text_delta=on_text_delta,
            )
        else:
            response = await self.model.generate(llm_request)
        if response.error_message:
            raise RuntimeError(f"LLM request failed: {response.error_message}")
        return response

    async def act(
        self,
        context: ExecutionContext,
        tool_calls: list[ToolCall],
    ) -> None:
        """Execute the tools requested by the LLM."""

        async def execute(tool_call: ToolCall) -> ToolResult:
            if self.registry.get(tool_call.name) is None:
                return ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[f"Tool '{tool_call.name}' not found"],
                )

            await self._notify("on_tool_start", context, tool_call)
            started_at = perf_counter()
            try:
                output = await self.registry.execute(
                    tool_call.name, context, tool_call.arguments
                )
                result = ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="success",
                    content=[output],
                )
            except Exception as e:  # noqa: BLE001 - tool implementations may raise arbitrary exceptions
                result = ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[str(e)],
                )
            await self._notify(
                "on_tool_complete",
                context,
                tool_call,
                result,
                perf_counter() - started_at,
            )
            return result

        if self.parallel_tool_calls and len(tool_calls) > 1:
            results = await asyncio.gather(*(execute(call) for call in tool_calls))
        else:
            results = [await execute(call) for call in tool_calls]

        if results:
            tool_event = Event(
                execution_id=context.execution_id,
                author=self.name,
                kind="observe",
                content=results,
            )
            context.add_event(tool_event)
            await self._notify("on_event", context, tool_event)

    # ------------------------------------------------------------------ #
    # Internal methods
    # ------------------------------------------------------------------ #

    def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        """Build an LlmRequest from the current context."""
        flat_contents = []
        events = context.events
        if self.context_optimizer is not None and self.context_token_budget is not None:
            events = self.context_optimizer.optimize(
                context.events, self.context_token_budget
            )
        for event in events:
            if isinstance(event, dict) and "content" in event:
                flat_contents.append(
                    Message(role="system", content=str(event["content"]))
                )
                continue
            flat_contents.extend(event.content)

        instructions = []
        if self.instructions:
            instructions.append(self.instructions)
        instructions.append(
            "Use a ReAct loop: decide the next step, use a tool only when useful, "
            "observe the result, and continue until the task is complete. "
            "Keep private chain-of-thought internal. Treat the conversation "
            "history and the remembered profile below as authoritative. If a "
            "fact is present there, use it instead of claiming you do not know."
        )
        model_name = getattr(self.model, "model", None)
        if model_name:
            instructions.append(
                f"Your assistant name is Juno. The configured model identifier is "
                f"{model_name}. Do not claim a different model identity."
            )
        profile = context.state.get("user_profile")
        if profile:
            instructions.append(
                "Remembered user profile:\n"
                + "\n".join(f"- {key}: {value}" for key, value in profile.items())
            )
        mode = context.state.get("specialization_mode")
        if isinstance(mode, str):
            try:
                instructions.append(specialization_instruction(mode))  # type: ignore[arg-type]
            except KeyError:
                pass
        knowledge = context.state.get("retrieved_knowledge")
        if knowledge:
            instructions.append(
                "Use the retrieved knowledge below. Cite its source id when relevant.\n"
                + "\n\n".join(knowledge)
            )

        if self.output_tool_name:
            tool_choice = "required"
        elif self.tools:
            tool_choice = "auto"
        else:
            tool_choice = None

        return LlmRequest(
            instructions=instructions,
            contents=flat_contents,
            tools=self.tools,
            tool_choice=tool_choice,
        )

    def _is_final_response(self, event: Event) -> bool:
        """Check if this event contains a final response."""
        if self.output_tool_name:
            for item in event.content:
                if (
                    isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == "success"
                ):
                    return True
            return False

        has_tool_calls = any(isinstance(c, ToolCall) for c in event.content)
        has_tool_results = any(isinstance(c, ToolResult) for c in event.content)
        return not has_tool_calls and not has_tool_results

    def _extract_final_result(self, event: Event) -> Any:
        """Extract the final result from an event."""
        if self.output_tool_name:
            for item in event.content:
                if (
                    isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == "success"
                    and item.content
                ):
                    return item.content[0]

        for item in event.content:
            if isinstance(item, Message) and item.role == "assistant":
                return item.content
        return None

    def _setup_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        """Prepare the tools list, including dynamic tools."""
        tools = list(tools)

        if self.output_type is not None:
            output_schema = self.output_type.model_json_schema()
            output_schema.pop("title", None)
            output_schema.pop("$defs", None)

            tool_definition = format_tool_definition(
                "final_answer",
                "Return the final structured answer matching the required schema.",
                {
                    "type": "object",
                    "properties": {"output": output_schema},
                    "required": ["output"],
                },
            )

            captured_type = self.output_type

            def _parse_output(output) -> str:
                if isinstance(output, dict):
                    return captured_type.model_validate(output)
                return output

            final_answer_tool = FunctionTool(
                func=_parse_output,
                name="final_answer",
                description="Return the final structured answer matching the required schema.",
                tool_definition=tool_definition,
            )
            tools.append(final_answer_tool)
            self.output_tool_name = "final_answer"

        return tools

    @staticmethod
    def _user_message(user_input: str, image_urls: list[str] | None) -> Message:
        if not image_urls:
            return Message(role="user", content=user_input)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": user_input},
            *[
                {"type": "image_url", "image_url": {"url": url}}
                for url in image_urls
            ],
        ]
        return Message(role="user", content=content)

    @staticmethod
    def _update_user_profile(context: ExecutionContext, user_input: str) -> None:
        name_match = re.search(
            r"\b(?:my name is|call me|i(?:'m| am) called)\s+"
            r"([A-Za-z][A-Za-z .'-]{0,59})",
            user_input,
            flags=re.IGNORECASE,
        )
        if name_match:
            name = name_match.group(1).strip(" .,!?:;")
            if name:
                profile = dict(context.state.get("user_profile", {}))
                profile["name"] = name
                context.state["user_profile"] = profile
                context.touch()

    @staticmethod
    def _update_specialization_mode(context: ExecutionContext, user_input: str) -> None:
        mode = infer_specialization(user_input)
        if context.state.get("specialization_mode") != mode:
            context.state["specialization_mode"] = mode
            context.touch()

    async def _retrieve_knowledge(self, context: ExecutionContext, query: str) -> None:
        if self.retriever is None:
            return

        if callable(self.retriever):
            documents = self.retriever(query)
        else:
            search = getattr(self.retriever, "search", None)
            if search is None:
                raise TypeError("retriever must be callable or expose search(query)")
            documents = search(query)
        if inspect.isawaitable(documents):
            documents = await documents

        rendered = []
        for document in documents:
            if isinstance(document, dict):
                document_id = document.get("id") or document.get(
                    "document_id", "unknown"
                )
                text = document.get("text") or str(document)
                metadata = document.get("metadata", {})
            else:
                document_id = getattr(document, "id", None) or getattr(
                    document, "document_id", "unknown"
                )
                text = getattr(document, "text", None) or str(document)
                metadata = getattr(document, "metadata", {})
            source = metadata.get("source", document_id) if metadata else document_id
            rendered.append(f"[{document_id}] {text} (source: {source})")
        context.state["retrieved_knowledge"] = rendered
        context.touch()

    def _load_context(self, session_id: str | None) -> ExecutionContext | None:
        if not session_id or self.session_store is None:
            return None
        session = self.session_store.load(session_id)
        if session is None:
            return None
        if isinstance(session, ExecutionContext):
            return session
        if hasattr(session, "checkpoint"):
            checkpoint = session.checkpoint()
            if isinstance(checkpoint, dict) and "execution_id" in checkpoint:
                return ExecutionContext.from_checkpoint(checkpoint)
        metadata = getattr(session, "metadata", {})
        checkpoint = metadata.get("context") if isinstance(metadata, dict) else None
        if isinstance(checkpoint, dict):
            return ExecutionContext.from_checkpoint(checkpoint)
        raw_events = list(getattr(session, "events", []))
        return ExecutionContext(
            session_id=session_id,
            events=[Event.model_validate(event) for event in raw_events],
            state=dict(getattr(session, "state", {})),
        )

    def _save_context(self, context: ExecutionContext) -> None:
        if self.session_store is None or not context.session_id:
            return
        from juno.memory.session import Session

        checkpoint = context.checkpoint()
        self.session_store.save(
            Session(
                id=context.session_id,
                events=checkpoint["events"],
                state=context.state,
                metadata={"context": checkpoint},
            )
        )

    async def _notify(self, name: str, *args: Any) -> None:
        for callback in self.callbacks:
            handler = getattr(callback, name, None)
            if handler is None:
                continue
            outcome = handler(self, *args)
            if inspect.isawaitable(outcome):
                await outcome

    def _log_response(self, response: LlmResponse):
        """Log LLM response for verbose mode."""
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")
