"""Thread-safe observability primitives for Juno.

OpenTelemetry is optional.  When it is not installed, all operations remain
fully functional and only use Juno's in-process counters and trace records.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MetricsSnapshot:
    """Immutable point-in-time view of Juno counters."""

    requests: int = 0
    api_calls: int = 0
    tokens: int = 0
    errors: int = 0
    task_latency: float = 0.0
    task_latency_seconds: float = 0.0
    task_latency_count: int = 0


class Telemetry:
    """In-process telemetry with optional OpenTelemetry integration."""

    def __init__(self, *, trace_path: str | Path | None = None) -> None:
        self.trace_path = Path(trace_path) if trace_path else None
        self._lock = threading.RLock()
        self._metrics = {
            "requests": 0,
            "api_calls": 0,
            "tokens": 0,
            "errors": 0,
            "task_latency": 0.0,
            "task_latency_count": 0,
        }
        self._records: list[dict[str, Any]] = []
        self._otel_tracer = None
        try:
            from opentelemetry import trace

            self._otel_tracer = trace.get_tracer("juno")
        except (ImportError, RuntimeError):
            pass

    def _record(self, kind: str, **attributes: Any) -> dict[str, Any]:
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "kind": kind,
            **attributes,
        }
        with self._lock:
            self._records.append(record)
            if self.trace_path is not None:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, default=str) + "\n")
        return record

    def record_request(self, count: int = 1) -> None:
        with self._lock:
            self._metrics["requests"] += count
        self._record("request", count=count)

    def record_api_call(self, count: int = 1) -> None:
        with self._lock:
            self._metrics["api_calls"] += count
        self._record("api_call", count=count)

    def record_tokens(self, count: int = 1) -> None:
        with self._lock:
            self._metrics["tokens"] += count
        self._record("tokens", count=count)

    def record_error(self, count: int = 1) -> None:
        with self._lock:
            self._metrics["errors"] += count
        self._record("error", count=count)

    def record_task_latency(self, seconds: float) -> None:
        with self._lock:
            self._metrics["task_latency"] += float(seconds)
            self._metrics["task_latency_count"] += 1
        self._record("task_latency", seconds=float(seconds))

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            total = float(self._metrics["task_latency"])
            count = int(self._metrics["task_latency_count"])
            return MetricsSnapshot(
                requests=int(self._metrics["requests"]),
                api_calls=int(self._metrics["api_calls"]),
                tokens=int(self._metrics["tokens"]),
                errors=int(self._metrics["errors"]),
                task_latency=total,
                task_latency_seconds=total,
                task_latency_count=count,
            )

    @contextmanager
    def span(
        self, name: str, *, attributes: dict[str, Any] | None = None
    ) -> Iterator[Any]:
        """Create a context span and trace its outcome."""
        started = time.perf_counter()
        otel_span = None
        if self._otel_tracer is not None:
            otel_span = self._otel_tracer.start_span(name, attributes=attributes)
        span_record = self._record("span_start", name=name, attributes=attributes or {})
        error: BaseException | None = None
        try:
            yield span_record
        except BaseException as exc:
            error = exc
            raise
        finally:
            elapsed = time.perf_counter() - started
            self._record(
                "span_end",
                name=name,
                duration_seconds=elapsed,
                error=str(error) if error else None,
            )
            if otel_span is not None:
                if error is not None:
                    otel_span.record_exception(error)
                otel_span.end()

    def start_span(self, name: str, *, attributes: dict[str, Any] | None = None):
        """Alias for span(), for callers that prefer start/end naming."""
        return self.span(name, attributes=attributes)

    def record_event(self, name: str, **attributes: Any) -> dict[str, Any]:
        return self._record("event", name=name, attributes=attributes)

    def log(
        self,
        message: str,
        *,
        level: int = logging.INFO,
        **attributes: Any,
    ) -> dict[str, Any]:
        record = self._record(
            "log",
            level=logging.getLevelName(level),
            message=message,
            attributes=attributes,
        )
        getattr(logging.getLogger("juno"), logging.getLevelName(level).lower())(
            message,
            extra={"juno": attributes},
        )
        return record

    def trace_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(record) for record in self._records]

    def export_jsonl(self, path: str | Path) -> Path:
        """Export all in-memory trace records to a JSON Lines file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            records = [dict(record) for record in self._records]
        with destination.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, default=str) + "\n")
        return destination

    def export_trace(self, path: str | Path) -> Path:
        """Backward-friendly alias for JSONL trace export."""
        return self.export_jsonl(path)

    export_traces = export_trace


class TelemetryCallback:
    """Adapt Agent lifecycle callbacks to :class:`Telemetry` records."""

    def __init__(self, telemetry: Telemetry) -> None:
        self.telemetry = telemetry

    def on_run_start(self, agent: Any, context: Any) -> None:
        self.telemetry.record_request()
        self.telemetry.record_event(
            "run_start",
            agent=agent.name,
            execution_id=context.execution_id,
            session_id=context.session_id,
        )

    def on_llm_request(self, agent: Any, context: Any, request: Any) -> None:
        self.telemetry.record_api_call()
        self.telemetry.record_event(
            "llm_request",
            agent=agent.name,
            execution_id=context.execution_id,
            message_count=len(request.contents),
            tool_count=len(request.tools),
        )

    def on_llm_response(
        self, agent: Any, context: Any, response: Any, latency: float
    ) -> None:
        usage = response.usage_metadata
        self.telemetry.record_tokens(int(usage.get("total_tokens", 0) or 0))
        self.telemetry.record_event(
            "llm_response",
            agent=agent.name,
            execution_id=context.execution_id,
            latency_seconds=latency,
            content_items=len(response.content),
            usage=usage,
        )

    def on_event(self, agent: Any, context: Any, event: Any) -> None:
        self.telemetry.record_event(
            event.kind,
            agent=agent.name,
            execution_id=context.execution_id,
            author=event.author,
            content_count=len(event.content),
        )

    def on_tool_complete(
        self,
        agent: Any,
        context: Any,
        call: Any,
        result: Any,
        latency: float,
    ) -> None:
        self.telemetry.record_event(
            "tool_complete",
            agent=agent.name,
            execution_id=context.execution_id,
            tool=call.name,
            status=result.status,
            latency_seconds=latency,
        )
        if result.status == "error":
            self.telemetry.record_error()

    def on_run_complete(self, agent: Any, result: Any, latency: float) -> None:
        self.telemetry.record_task_latency(latency)
        self.telemetry.record_event(
            "run_complete",
            agent=agent.name,
            execution_id=result.context.execution_id,
            status=result.status,
            latency_seconds=latency,
        )

    def on_run_error(
        self, agent: Any, context: Any, error: BaseException, latency: float
    ) -> None:
        self.telemetry.record_error()
        self.telemetry.record_task_latency(latency)
        self.telemetry.record_event(
            "run_error",
            agent=agent.name,
            execution_id=context.execution_id,
            error=repr(error),
            latency_seconds=latency,
        )
