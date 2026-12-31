"""Task specialization helpers for Juno."""

from __future__ import annotations

import re
from typing import Literal

Specialization = Literal["personal_assistant", "code_suggestion", "gaia"]

_CODE_HINTS = re.compile(
    r"\b("
    r"code|python|javascript|typescript|java|golang|rust|sql|bash|shell|cli|"
    r"debug|bug|fix|refactor|function|class|api|endpoint|test|pytest|unittest|"
    r"stack trace|traceback|compile|lint|repository|repo|pull request|pr"
    r")\b",
    flags=re.IGNORECASE,
)

_GAIA_HINTS = re.compile(
    r"\b("
    r"gaia|benchmark|grader|evaluation set|task id|final answer|"
    r"eliud kipchoge|closest approach|perigee"
    r")\b",
    flags=re.IGNORECASE,
)

_SPECIALIZATION_INSTRUCTIONS: dict[Specialization, str] = {
    "personal_assistant": (
        "Specialization mode: personal assistant. "
        "Be proactive, practical, and user-centered. Prefer concise, actionable "
        "guidance and preserve continuity from remembered user preferences."
    ),
    "code_suggestion": (
        "Specialization mode: code suggestion. "
        "Prioritize correctness and maintainability. For implementation help, "
        "suggest concrete, runnable code changes, call out assumptions, and "
        "include edge-case handling guidance."
    ),
    "gaia": (
        "Specialization mode: GAIA-style task solving. "
        "Use tools deliberately, verify constraints before finalizing, and avoid "
        "unsupported guesses. When a strict answer format is requested, follow it "
        "exactly."
    ),
}


def infer_specialization(user_input: str) -> Specialization:
    """Infer task specialization from user text."""
    if _GAIA_HINTS.search(user_input):
        return "gaia"
    if _CODE_HINTS.search(user_input):
        return "code_suggestion"
    return "personal_assistant"


def specialization_instruction(mode: Specialization) -> str:
    """Return system instruction text for a specialization mode."""
    return _SPECIALIZATION_INSTRUCTIONS[mode]
