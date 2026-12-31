"""Token-budget context trimming."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any


class ContextOptimizer:
    def __init__(self, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token

    @staticmethod
    def _text(event: Any) -> str:
        if hasattr(event, "content") and hasattr(event, "kind"):
            chunks: list[str] = []
            for item in getattr(event, "content", []):
                if hasattr(item, "role") and hasattr(item, "content"):
                    content = item.content
                    if isinstance(content, str):
                        chunks.append(content)
                    else:
                        chunks.append(json.dumps(content, default=str))
                elif hasattr(item, "name") and hasattr(item, "arguments"):
                    chunks.append(
                        f"{item.name} {json.dumps(item.arguments, sort_keys=True, default=str)}"
                    )
                elif hasattr(item, "name") and hasattr(item, "status"):
                    chunks.append(
                        f"{item.name} {item.status} {json.dumps(getattr(item, 'content', []), default=str)}"
                    )
                else:
                    chunks.append(str(item))
            return " ".join(chunks)
        if isinstance(event, str):
            return event
        if isinstance(event, dict):
            for key in ("content", "text", "message"):
                value = event.get(key)
                if value is not None:
                    return str(value)
        return str(event)

    @staticmethod
    def _event_kind(event: Any) -> str | None:
        if hasattr(event, "kind"):
            return str(event.kind)
        if isinstance(event, dict):
            kind = event.get("kind")
            return str(kind) if kind is not None else None
        return None

    @classmethod
    def _group_events(cls, events: list[Any]) -> list[list[Any]]:
        groups: list[list[Any]] = []
        index = 0
        while index < len(events):
            current = events[index]
            kind = cls._event_kind(current)
            if (
                kind == "think"
                and index + 1 < len(events)
                and cls._event_kind(events[index + 1]) == "observe"
            ):
                groups.append([current, events[index + 1]])
                index += 2
                continue
            groups.append([current])
            index += 1
        return groups

    @classmethod
    def _is_first_user_input(cls, event: Any) -> bool:
        if cls._event_kind(event) != "input":
            return False
        content = getattr(event, "content", None)
        if isinstance(content, list):
            for item in content:
                role = getattr(item, "role", None)
                if role == "user":
                    return True
        return True

    def estimate_tokens(self, events: Iterable[Any]) -> int:
        total_chars = sum(len(self._text(event)) for event in events)
        return int(total_chars / self.chars_per_token)

    def optimize(
        self,
        events: list[Any],
        token_budget: int,
        summarize: Callable[[list[Any]], str] | None = None,
    ) -> list[Any]:
        if token_budget < 0:
            raise ValueError("token_budget must be non-negative")
        if self.estimate_tokens(events) <= token_budget:
            return list(events)

        char_budget = int(token_budget * self.chars_per_token)
        groups = self._group_events(events)
        retained_from_end: list[list[Any]] = []
        used = 0
        for group in reversed(groups):
            size = sum(len(self._text(event)) for event in group)
            if not retained_from_end or used + size <= char_budget:
                retained_from_end.append(group)
                used += size
            else:
                break

        retained_groups = list(reversed(retained_from_end))
        first_user_group = next(
            (group for group in groups if self._is_first_user_input(group[0])),
            None,
        )
        if first_user_group is not None and first_user_group not in retained_groups:
            retained_groups.insert(0, first_user_group)

        retained_ids = {
            id(event) for group in retained_groups for event in group
        }
        kept = [event for event in events if id(event) in retained_ids]
        removed = [event for event in events if id(event) not in retained_ids]
        if summarize is not None and removed:
            summary = summarize(removed)
            if summary:
                kept.insert(0, {"role": "system", "content": f"Summary: {summary}"})
        return kept

    def trim(
        self,
        events: list[Any],
        token_budget: int,
        summarize: Callable[[list[Any]], str] | None = None,
    ) -> list[Any]:
        return self.optimize(events, token_budget, summarize)
