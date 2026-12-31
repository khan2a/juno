"""Composition root for a fully configured Juno assistant."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from juno.agent import Agent
from juno.config import JunoSettings
from juno.context import AgentResult
from juno.llm import LlmClient
from juno.memory import ContextOptimizer, JsonFileSessionStore, LongTermMemory
from juno.observability import Telemetry, TelemetryCallback
from juno.planning import DeterministicPlanner, Evidence, Plan
from juno.rag import RAG
from juno.sandbox import E2BSandbox, LocalSubprocessSandbox, Sandbox
from juno.skills import Skill, SkillLoader
from juno.tools.base import BaseTool, FunctionTool
from juno.tools.finance import draw_stock_chart, generate_visual
from juno.tools.registry import ToolPolicy


@dataclass
class Juno:
    """Configured assistant and its stateful infrastructure."""

    agent: Agent
    settings: JunoSettings
    telemetry: Telemetry
    session_store: JsonFileSessionStore
    long_term_memory: LongTermMemory
    rag: RAG
    sandbox: Sandbox | None
    skills: list[Skill]

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        verbose: bool = False,
        image_urls: list[str] | None = None,
    ) -> AgentResult:
        return await self.agent.run(
            prompt,
            session_id=session_id,
            verbose=verbose,
            image_urls=image_urls,
        )

    async def run_stream(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        image_urls: list[str] | None = None,
    ) -> AgentResult:
        return await self.agent.run_stream(
            prompt,
            session_id=session_id,
            on_text_delta=on_text_delta,
            image_urls=image_urls,
        )

    def close(self) -> None:
        if self.sandbox is not None:
            self.sandbox.close()
        self.long_term_memory.close()

    async def aclose(self) -> None:
        """Close asynchronous clients before releasing synchronous resources."""
        close = getattr(self.agent.model, "close", None)
        if close is not None:
            await close()
        self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _sandbox(settings: JunoSettings) -> Sandbox | None:
    if settings.sandbox == "none":
        return None
    if settings.sandbox == "e2b":
        return E2BSandbox(api_key=os.getenv("E2B_API_KEY"))
    if settings.sandbox == "local":
        return LocalSubprocessSandbox(
            trusted=True,
            timeout=settings.tool_timeout,
        )
    raise ValueError("JUNO_SANDBOX must be one of: none, local, e2b")


def _planning_tools(planner: DeterministicPlanner) -> list[BaseTool]:
    def create_plan(context, goal: str, steps: list[str] | None = None) -> dict:
        """Create a plan and store it in the execution state."""
        plan = planner.create_plan(goal, steps)
        plan.status = "active"
        context.state["plan"] = plan.to_dict()
        return plan.to_dict()

    def complete_step(context, step_id: str, result: str = "") -> dict:
        """Mark a planned step complete with its observed result."""
        raw = context.state.get("plan")
        if not raw:
            raise ValueError("No active plan")
        from juno.planning import PlanStep

        plan = Plan(
            goal=raw["goal"],
            steps=[PlanStep(**step) for step in raw.get("steps", [])],
            status=raw.get("status", "active"),
            metadata=raw.get("metadata", {}),
        )
        planner.mark_completed(plan, step_id, result)
        context.state["plan"] = plan.to_dict()
        return plan.to_dict()

    def reflect(context) -> dict:
        """Reflect on the current plan and recommend recovery or completion."""
        raw = context.state.get("plan")
        if not raw:
            return {"summary": "No plan has been created", "complete": False}
        from juno.planning import PlanStep

        plan = Plan(
            goal=raw["goal"],
            steps=[PlanStep(**step) for step in raw.get("steps", [])],
            status=raw.get("status", "active"),
            metadata=raw.get("metadata", {}),
        )
        evidence = [
            Evidence(
                source=step.id,
                content=str(step.result),
                supports=step.status == "completed",
            )
            for step in plan.steps
            if step.result is not None
        ]
        report = planner.reflect(plan, evidence)
        context.state["reflection"] = report.to_dict()
        return report.to_dict()

    return [
        FunctionTool(create_plan),
        FunctionTool(complete_step),
        FunctionTool(reflect),
    ]


def create_juno(
    settings: JunoSettings | None = None,
    *,
    tools: list[BaseTool] | None = None,
    mcp_tools: list[BaseTool] | None = None,
    sub_agents: list[Agent] | None = None,
    model: Any | None = None,
    active_skill_names: list[str] | None = None,
) -> Juno:
    """Build a standalone Juno assistant from environment-backed settings."""
    settings = settings or JunoSettings.from_env()
    root = Path(settings.data_dir).expanduser().resolve()
    session_store = JsonFileSessionStore(settings.session_root or root / "sessions")
    long_term_memory = LongTermMemory(settings.long_term_db or root / "memory.sqlite")
    rag = RAG(path=settings.rag_path or root / "rag.json")
    sandbox = _sandbox(settings)
    skill_loader = SkillLoader(settings.skills_path or root / "skills")
    skills = skill_loader.discover()
    telemetry = Telemetry(trace_path=settings.trace_path)

    runtime_tools = list(tools or [])
    runtime_tools.extend(mcp_tools or [])
    runtime_tools.extend(_planning_tools(DeterministicPlanner()))
    if settings.tavily_api_key:
        try:
            from juno.tools.search import WebSearchTool
        except ImportError as exc:
            raise RuntimeError(
                "TAVILY_API_KEY is configured, but web search support is missing. "
                "Install Juno with the 'search' extra."
            ) from exc
        runtime_tools.append(WebSearchTool())

    def remember(fact: str, source: str = "user") -> dict:
        """Persist a durable fact for future sessions."""
        return long_term_memory.save(text=fact, metadata={"source": source})

    def recall(query: str, limit: int = 5) -> list[dict]:
        """Recall durable facts from long-term memory."""
        return long_term_memory.search(query, limit=limit)

    runtime_tools.extend([FunctionTool(remember), FunctionTool(recall)])
    runtime_tools.append(
        FunctionTool(
            generate_visual,
            description=(
                "Generate a visual artifact for chart, view wireframe, or shape and "
                "return markdown with an image URL."
            ),
        )
    )
    runtime_tools.append(
        FunctionTool(
            draw_stock_chart,
            description=(
                "Fetch recent public stock close prices and produce a chart image "
                "link plus markdown."
            ),
        )
    )

    if sandbox is not None:

        async def execute_python(code: str) -> dict:
            """Execute Python and return stdout, stderr, exit status, and errors."""
            result = await asyncio.to_thread(sandbox.run_python, code)
            return result.to_dict()

        runtime_tools.append(FunctionTool(execute_python))

    for sub_agent in sub_agents or []:

        def _make_delegate(delegate_target: Agent):
            async def delegate(task: str) -> Any:
                result = await delegate_target.run(task)
                return result.output

            return delegate

        runtime_tools.append(
            FunctionTool(
                _make_delegate(sub_agent),
                name=f"delegate_{sub_agent.name}",
                description=f"Delegate a task to the {sub_agent.name} specialist.",
            )
        )

    skill_prompt = ""
    if skills:
        from juno.skills import generate_progressive_prompt

        skill_prompt = "\n\n" + generate_progressive_prompt(
            skills,
            active_names=active_skill_names,
        )

        def load_skill(name: str) -> str:
            """Load the full instructions for a discovered agent skill."""
            for skill in skills:
                if skill.name == name:
                    return skill.instructions
            raise KeyError(f"Unknown skill: {name}")

        runtime_tools.append(FunctionTool(load_skill))

    policies = {
        "remember": ToolPolicy(
            timeout_seconds=settings.tool_timeout,
            invalidates=("recall",),
        ),
        "recall": ToolPolicy(
            timeout_seconds=settings.tool_timeout,
            cache_ttl_seconds=10,
        ),
        "web_search": ToolPolicy(
            timeout_seconds=settings.tool_timeout,
            cache_ttl_seconds=60,
        ),
    }
    llm_config: dict[str, str] = {}
    api_base = settings.litellm_api_base()
    if api_base:
        llm_config["api_base"] = api_base
    if settings.api_key and not settings.model.lower().startswith(
        ("ollama/", "ollama:", "ollama_chat/")
    ):
        llm_config["api_key"] = settings.api_key

    agent = Agent(
        model=model
        or LlmClient(
            settings.litellm_model(),
            **llm_config,
        ),
        tools=runtime_tools,
        instructions=(
            "You are Juno, a capable personal AI assistant. Solve the task with "
            "evidence, tools, planning, and reflection. Use durable memory only "
            "for important reusable information. Prefer safe actions and report "
            "uncertainty explicitly. For current news, weather, prices, events, "
            "or any other time-sensitive question, use an available web_search "
            "tool before answering. Never claim that browsing is unavailable "
            "when a search tool is registered. For visual outputs such as charts, "
            "views, or shapes, use generate_visual. For public stock price charts "
            "from ticker symbols, use draw_stock_chart." + skill_prompt
        ),
        max_steps=settings.max_steps,
        name="juno",
        description="Personal AI assistant for research, analysis, action, and code.",
        callbacks=[TelemetryCallback(telemetry)],
        session_store=session_store,
        retriever=rag,
        tool_policies=policies,
        context_optimizer=ContextOptimizer(),
        context_token_budget=settings.context_window,
    )
    return Juno(
        agent=agent,
        settings=settings,
        telemetry=telemetry,
        session_store=session_store,
        long_term_memory=long_term_memory,
        rag=rag,
        sandbox=sandbox,
        skills=skills,
    )


create_agent = create_juno
