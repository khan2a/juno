"""Execution context and agent result types for the agent framework.

The ExecutionContext class tracks the state and events of an agent's execution.
The AgentResult class encapsulates the output and context of an agent's execution.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from juno.models import Event


@dataclass
class ExecutionContext:
    """Central storage for all execution state."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str | None = None
    events: list[Event] = field(default_factory=list)
    current_step: int = 0
    state: dict[str, Any] = field(default_factory=dict)
    final_result: str | BaseModel | None = None
    status: str = "idle"
    created_at: float = field(default_factory=lambda: datetime.now(tz=UTC).timestamp())
    updated_at: float = field(default_factory=lambda: datetime.now(tz=UTC).timestamp())
    trace_id: str | None = None

    def add_event(self, event: Event) -> None:
        """Append an event to the execution history."""
        self.events.append(event)
        self.touch()

    def increment_step(self) -> None:
        """Move to the next execution step."""
        self.current_step += 1
        self.touch()

    def touch(self) -> None:
        """Record a state mutation timestamp."""
        self.updated_at = datetime.now(tz=UTC).timestamp()

    def checkpoint(self) -> dict[str, Any]:
        """Return a serializable checkpoint suitable for persistent state."""
        return {
            "execution_id": self.execution_id,
            "session_id": self.session_id,
            "events": [event.model_dump(mode="json") for event in self.events],
            "current_step": self.current_step,
            "state": self.state,
            "final_result": (
                self.final_result.model_dump()
                if isinstance(self.final_result, BaseModel)
                else self.final_result
            ),
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any]) -> ExecutionContext:
        """Restore an execution context from a checkpoint."""
        return cls(
            execution_id=checkpoint["execution_id"],
            session_id=checkpoint.get("session_id"),
            events=[
                Event.model_validate(event) for event in checkpoint.get("events", [])
            ],
            current_step=checkpoint.get("current_step", 0),
            state=checkpoint.get("state", {}),
            final_result=checkpoint.get("final_result"),
            status=checkpoint.get("status", "idle"),
            created_at=checkpoint.get("created_at", datetime.now(tz=UTC).timestamp()),
            updated_at=checkpoint.get("updated_at", datetime.now(tz=UTC).timestamp()),
            trace_id=checkpoint.get("trace_id"),
        )


@dataclass
class AgentResult:
    """Result of an agent execution."""

    output: Any  # str | BaseModel
    context: ExecutionContext
    status: str = "completed"
    pending_tool_calls: list[Any] = field(default_factory=list)
