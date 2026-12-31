"""Deterministic planning and reflection helpers.

The models in this module intentionally have no dependency on an LLM or an
agent implementation.  Applications can use them directly or wrap the
``PlanningTools`` methods with a tool adapter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

StepStatus = Literal["pending", "in_progress", "completed", "failed", "skipped"]
PlanStatus = Literal["draft", "active", "completed", "failed"]


@dataclass
class PlanStep:
    id: str = ""
    description: str = ""
    status: StepStatus = "pending"
    dependencies: list[str] = field(default_factory=list)
    result: object | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class Plan:
    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    status: PlanStatus = "draft"
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class Evidence:
    source: str
    content: str
    supports: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ReflectionReport:
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    complete: bool = False
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class Planner(Protocol):
    """Minimal interface for planners."""

    def create_plan(self, goal: str, steps: list[str] | None = None) -> Plan: ...

    def get_next_step(self, plan: Plan) -> PlanStep | None: ...

    def reflect(
        self, plan: Plan, evidence: list[Evidence] | None = None
    ) -> ReflectionReport: ...


class DeterministicPlanner:
    """Create and update plans without calling an external model."""

    def create_plan(
        self,
        goal: str,
        steps: list[str] | list[PlanStep] | None = None,
    ) -> Plan:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("plan goal must be a non-empty string")

        if not steps:
            plan_steps = [PlanStep(id="step-1", description=goal.strip())]
        else:
            plan_steps = []
            previous_id: str | None = None
            for index, step in enumerate(steps, start=1):
                if isinstance(step, PlanStep):
                    item = PlanStep(
                        id=step.id,
                        description=step.description,
                        status=step.status,
                        dependencies=list(step.dependencies),
                        result=step.result,
                        metadata=dict(step.metadata),
                    )
                else:
                    description = str(step).strip()
                    if not description:
                        raise ValueError("plan step descriptions must not be empty")
                    dependencies = [previous_id] if previous_id is not None else []
                    item = PlanStep(
                        id=f"step-{index}",
                        description=description,
                        dependencies=dependencies,
                    )
                    previous_id = item.id
                plan_steps.append(item)
        return Plan(goal=goal.strip(), steps=plan_steps)

    def get_next_step(self, plan: Plan) -> PlanStep | None:
        completed = {step.id for step in plan.steps if step.status == "completed"}
        for step in plan.steps:
            if step.status != "pending":
                continue
            if all(dependency in completed for dependency in step.dependencies):
                return step
        return None

    def mark_in_progress(self, plan: Plan, step_id: str) -> Plan:
        step = self._find_step(plan, step_id)
        step.status = "in_progress"
        plan.status = "active"
        return plan

    def mark_completed(
        self, plan: Plan, step_id: str, result: object | None = None
    ) -> Plan:
        step = self._find_step(plan, step_id)
        step.status = "completed"
        step.result = result
        if all(item.status == "completed" for item in plan.steps):
            plan.status = "completed"
        else:
            plan.status = "active"
        return plan

    def mark_failed(
        self, plan: Plan, step_id: str, result: object | None = None
    ) -> Plan:
        step = self._find_step(plan, step_id)
        step.status = "failed"
        step.result = result
        plan.status = "failed"
        return plan

    def reflect(
        self,
        plan: Plan,
        evidence: list[Evidence] | None = None,
    ) -> ReflectionReport:
        evidence = list(evidence or [])
        total = len(plan.steps)
        completed = sum(step.status == "completed" for step in plan.steps)
        failed = sum(step.status == "failed" for step in plan.steps)
        complete = total > 0 and completed == total
        summary = f"{completed}/{total} steps completed"
        if failed:
            summary += f"; {failed} failed"

        recommendations: list[str] = []
        if not complete:
            next_step = self.get_next_step(plan)
            if next_step is not None:
                recommendations.append(
                    f"Continue with {next_step.id}: {next_step.description}"
                )
            elif plan.status != "failed":
                recommendations.append("Resolve blocked or skipped steps")

        return ReflectionReport(
            summary=summary,
            evidence=evidence,
            complete=complete,
            recommendations=recommendations,
        )

    @staticmethod
    def _find_step(plan: Plan, step_id: str) -> PlanStep:
        for step in plan.steps:
            if step.id == step_id:
                return step
        raise KeyError(f"unknown plan step: {step_id}")


# Backward-friendly short name.
PlannerImplementation = DeterministicPlanner


class PlanningTools:
    """Plain tool-style facade for agent integrations."""

    def __init__(self, planner: DeterministicPlanner | None = None) -> None:
        self.planner = planner or DeterministicPlanner()

    def create_plan(
        self, goal: str, steps: list[str] | None = None
    ) -> dict[str, object]:
        return self.planner.create_plan(goal, steps).to_dict()

    def next_step(self, plan: Plan) -> dict[str, object] | None:
        step = self.planner.get_next_step(plan)
        return step.to_dict() if step else None

    def reflect(
        self,
        plan: Plan,
        evidence: list[Evidence] | None = None,
    ) -> dict[str, object]:
        return self.planner.reflect(plan, evidence).to_dict()


def create_plan(goal: str, steps: list[str] | None = None) -> Plan:
    return DeterministicPlanner().create_plan(goal, steps)


def next_step(plan: Plan) -> PlanStep | None:
    return DeterministicPlanner().get_next_step(plan)


def reflect(plan: Plan, evidence: list[Evidence] | None = None) -> ReflectionReport:
    return DeterministicPlanner().reflect(plan, evidence)
