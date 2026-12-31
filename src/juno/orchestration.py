"""Small, dependency-free agent workflow primitives."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from typing import Any, Protocol


class AgentProtocol(Protocol):
    async def run(self, input: Any, state: dict[str, Any] | None = None) -> Any: ...


def _await_result(result: Any) -> Any:
    if inspect.isawaitable(result):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(result)
        raise RuntimeError(
            "run_sync cannot be used from an active event loop; use await run(...) instead."
        )
    return result


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _agent_output(result: Any) -> Any:
    output = getattr(result, "output", None)
    return output if output is not None else result


async def _invoke_agent(
    agent: Any,
    value: Any,
    state: dict[str, Any] | None = None,
) -> Any:
    method = getattr(agent, "run", None)
    if not callable(method):
        raise TypeError(f"{type(agent).__name__} does not implement run()")

    signature = inspect.signature(method)
    parameters = list(signature.parameters.values())
    kwargs: dict[str, Any] = {}
    if len(parameters) >= 2 and parameters[1].name == "state":
        kwargs["state"] = deepcopy(state)
    elif len(parameters) == 0:
        return _agent_output(await _maybe_await(method()))

    result = method(deepcopy(value), **kwargs)
    result = await _maybe_await(result)
    return _agent_output(result)


class SequentialWorkflow:
    def __init__(self, agents: Iterable[AgentProtocol]) -> None:
        self.agents = list(agents)

    async def run(
        self,
        input: Any = None,
        state: dict[str, Any] | None = None,
    ) -> Any:
        current = deepcopy(input)
        branch_state = deepcopy(state) if state is not None else {}
        for agent in self.agents:
            current = await _invoke_agent(agent, current, branch_state)
            branch_state["output"] = deepcopy(current)
        return deepcopy(current)

    def run_sync(self, input: Any = None, state: dict[str, Any] | None = None) -> Any:
        return _await_result(self.run(input, state))


class ParallelWorkflow:
    def __init__(self, agents: Iterable[AgentProtocol]) -> None:
        self.agents = list(agents)

    async def run(
        self,
        input: Any = None,
        state: dict[str, Any] | None = None,
    ) -> list[Any]:
        branch_state = deepcopy(state) if state is not None else {}
        return list(
            await asyncio.gather(
                *[
                    _invoke_agent(agent, deepcopy(input), deepcopy(branch_state))
                    for agent in self.agents
                ]
            )
        )

    def run_sync(
        self, input: Any = None, state: dict[str, Any] | None = None
    ) -> list[Any]:
        return _await_result(self.run(input, state))


class LoopWorkflow:
    def __init__(
        self,
        agent: AgentProtocol,
        *,
        max_iterations: int = 10,
        stop: Callable[[Any, int], bool] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.agent = agent
        self.max_iterations = max_iterations
        self.stop = stop

    async def run(
        self,
        input: Any = None,
        state: dict[str, Any] | None = None,
    ) -> Any:
        current = deepcopy(input)
        branch_state = deepcopy(state) if state is not None else {}
        for iteration in range(self.max_iterations):
            current = await _invoke_agent(self.agent, current, deepcopy(branch_state))
            branch_state["output"] = deepcopy(current)
            if self.stop is not None:
                stopped = self.stop(deepcopy(current), iteration)
                if inspect.isawaitable(stopped):
                    stopped = await stopped
                if stopped:
                    break
        return deepcopy(current)

    def run_sync(self, input: Any = None, state: dict[str, Any] | None = None) -> Any:
        return _await_result(self.run(input, state))


class TeamRouter:
    def __init__(
        self,
        agents: Mapping[str, AgentProtocol] | Iterable[AgentProtocol],
        router: Callable[[Any, Any], str | AgentProtocol] | None = None,
    ) -> None:
        if isinstance(agents, Mapping):
            self.agents = dict(agents)
        else:
            named_agents: dict[str, AgentProtocol] = {}
            for agent in agents:
                name = getattr(agent, "name", type(agent).__name__)
                named_agents[str(name)] = agent
            self.agents = named_agents
        self.router = router

    async def run(
        self,
        input: Any = None,
        state: dict[str, Any] | None = None,
    ) -> Any:
        branch_state = deepcopy(state) if state is not None else {}

        if self.router is None:
            if len(self.agents) != 1:
                raise ValueError(
                    "a router function is required when multiple agents are configured"
                )
            agent = next(iter(self.agents.values()))
        else:
            route = self.router(deepcopy(input), deepcopy(branch_state))
            if inspect.isawaitable(route):
                route = await route
            if isinstance(route, str):
                if route not in self.agents:
                    raise KeyError(f"unknown routed agent: {route}")
                agent = self.agents[route]
            elif callable(getattr(route, "run", None)):
                agent = route
            else:
                raise TypeError("router must return an agent name or AgentProtocol")

        return await _invoke_agent(agent, deepcopy(input), branch_state)

    def run_sync(self, input: Any = None, state: dict[str, Any] | None = None) -> Any:
        return _await_result(self.run(input, state))
