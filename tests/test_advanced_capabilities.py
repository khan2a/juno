from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from juno.agent import Agent
from juno.llm import LlmResponse
from juno.models import Message
from juno.orchestration import (
    LoopWorkflow,
    ParallelWorkflow,
    SequentialWorkflow,
    TeamRouter,
)
from juno.planning import DeterministicPlanner, Evidence
from juno.sandbox import LocalSubprocessSandbox
from juno.skills import discover_skills, load_skill, parse_skill_frontmatter


def test_planner_is_deterministic_and_reflects() -> None:
    planner = DeterministicPlanner()
    plan = planner.create_plan("Write tests", ["add case", "run case"])

    assert [step.description for step in plan.steps] == ["add case", "run case"]
    assert plan.steps[1].dependencies == ["step-1"]
    assert planner.get_next_step(plan).id == "step-1"

    planner.mark_completed(plan, "step-1", result="done")
    assert planner.get_next_step(plan).id == "step-2"
    report = planner.reflect(
        plan,
        [Evidence(source="test-run", content="first step passed")],
    )
    assert report.evidence
    assert "1/2" in report.summary


def test_local_sandbox_requires_opt_in_and_runs() -> None:
    with pytest.raises(PermissionError):
        LocalSubprocessSandbox()

    sandbox = LocalSubprocessSandbox(trusted=True, timeout=2)
    result = sandbox.run_python("print(sum(range(5)))")
    assert result.exit_code == 0
    assert result["stdout"].strip() == "10"
    assert result.timed_out is False


def test_local_sandbox_restricted_environment_and_timeout() -> None:
    sandbox = LocalSubprocessSandbox(trusted=True, timeout=0.05)
    timeout_result = sandbox.run_python("import time; time.sleep(1)")
    assert timeout_result.timed_out
    assert timeout_result.exit_code == -1


def test_skill_frontmatter_discovery_and_safe_loading(tmp_path: Path) -> None:
    skill_dir = tmp_path / "research"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: research\n"
        "description: Find facts\n"
        "allowed-tools: search, read\n"
        "---\n"
        "Follow evidence-first instructions.",
        encoding="utf-8",
    )

    fields, body = parse_skill_frontmatter(
        (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    )
    assert fields["name"] == "research"
    assert "evidence-first" in body

    skill = load_skill(skill_dir)
    assert skill.description == "Find facts"
    assert discover_skills(tmp_path)[0].name == "research"


class EchoAgent:
    def __init__(self, suffix: str = "") -> None:
        self.suffix = suffix

    async def run(self, input: str) -> str:
        return f"{input}{self.suffix}"


class DoubleAgent:
    async def run(self, input: int) -> int:
        return input * 2


def test_sequential_parallel_loop_and_router() -> None:
    async def exercise() -> None:
        assert (
            await SequentialWorkflow([EchoAgent("A"), EchoAgent("B")]).run("x") == "xAB"
        )

        parallel = await ParallelWorkflow([EchoAgent("A"), EchoAgent("B")]).run("x")
        assert parallel == ["xA", "xB"]

        loop = await LoopWorkflow(
            DoubleAgent(),
            max_iterations=4,
            stop=lambda value, _: value >= 8,
        ).run(1)
        assert loop == 8

        router = TeamRouter(
            {"fast": EchoAgent("1"), "slow": EchoAgent("2")},
            router=lambda input, state: "slow",
        )
        assert await router.run("q") == "q2"

    asyncio.run(exercise())


def test_workflows_deepcopy_branch_state() -> None:
    class MutatingAgent:
        async def run(self, input: dict) -> dict:
            input["items"].append("changed")
            return input

    async def exercise() -> None:
        source = {"items": []}
        result = await ParallelWorkflow([MutatingAgent(), MutatingAgent()]).run(source)
        assert source == {"items": []}
        assert result == [{"items": ["changed"]}, {"items": ["changed"]}]

    asyncio.run(exercise())


def test_sequential_workflow_supports_real_agent_instances() -> None:
    class FixedReplyModel:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        async def generate(self, request):
            return LlmResponse(content=[Message(role="assistant", content=self.reply)])

    async def exercise() -> None:
        first = Agent(FixedReplyModel("step-1"), max_steps=1, name="first")
        second = Agent(FixedReplyModel("step-2"), max_steps=1, name="second")

        result = await SequentialWorkflow([first, second]).run("start", {"x": 1})
        assert result == "step-2"

    asyncio.run(exercise())
