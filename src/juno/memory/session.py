"""Synchronous JSON-backed session storage."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Session:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: list[Any] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        updated = self.updated_at
        if isinstance(updated, datetime):
            updated = updated.isoformat()
        return {
            "id": self.id,
            "events": self.events,
            "state": self.state,
            "metadata": self.metadata,
            "updated_at": updated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        updated = data.get("updated_at")
        if isinstance(updated, str):
            try:
                updated = datetime.fromisoformat(updated)
            except ValueError:
                updated = datetime.now(UTC)
        elif not isinstance(updated, datetime):
            updated = datetime.now(UTC)
        return cls(
            id=str(data["id"]),
            events=list(data.get("events", [])),
            state=dict(data.get("state", {})),
            metadata=dict(data.get("metadata", {})),
            updated_at=updated,
        )


class SessionStore(Protocol):
    def save(self, session: Session) -> None: ...

    def load(self, session_id: str) -> Session | None: ...

    def list(self) -> list[Session]: ...


class JsonFileSessionStore:
    """Store sessions as isolated JSON files beneath a root directory."""

    _safe_id = re.compile(r"^[A-Za-z0-9_-]+$")

    def __init__(self, root_dir: str | os.PathLike[str]) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not self._safe_id.match(session_id):
            raise ValueError("Invalid session id")
        return self.root / f"{session_id}.json"

    def save(self, session: Session) -> None:
        session.updated_at = datetime.now(UTC)
        path = self._path(session.id)
        fd, temp_name = tempfile.mkstemp(prefix=".session-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(session.to_dict(), handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise

    def load(self, session_id: str) -> Session | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as handle:
            return Session.from_dict(json.load(handle))

    def list(self) -> list[Session]:
        sessions = []
        for path in sorted(self.root.glob("*.json")):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    sessions.append(Session.from_dict(json.load(handle)))
            except (json.JSONDecodeError, KeyError, OSError, TypeError):
                continue
        return sessions
