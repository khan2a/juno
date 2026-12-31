"""Deterministic and optional-LLM evaluation helpers."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RubricCriterion:
    name: str
    description: str = ""
    weight: float = 1.0


@dataclass(frozen=True)
class RubricCard:
    name: str
    criteria: tuple[RubricCriterion, ...] = field(default_factory=tuple)
    description: str = ""

    def __post_init__(self) -> None:
        for criterion in self.criteria:
            if criterion.weight < 0:
                raise ValueError("criterion weight must not be negative")

    @property
    def title(self) -> str:
        return self.name


@dataclass(frozen=True)
class EvaluationResult:
    overall: float
    scores: dict[str, int] = field(default_factory=dict)
    passed: bool = True
    feedback: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def overall_score(self) -> float:
        return self.overall

    @property
    def average_score(self) -> float:
        return self.overall


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def exact_match(actual: str, expected: str) -> int:
    """Return 5 for an exact normalized match, otherwise 1."""
    return 5 if _normalize(actual) == _normalize(expected) else 1


def relevance_score(actual: str, expected: str) -> int:
    """Return a deterministic 1-5 relevance score using token overlap."""
    left = set(re.findall(r"[a-z0-9]+", actual.lower()))
    right = set(re.findall(r"[a-z0-9]+", expected.lower()))
    if not left or not right:
        return 5 if not left and not right else 1
    overlap = len(left & right)
    score = overlap / max(len(right), 1)
    if score >= 0.9:
        return 5
    if score >= 0.7:
        return 4
    if score >= 0.5:
        return 3
    if score >= 0.25:
        return 2
    return 1


def evaluate_exact(
    actual: str, expected: str, *, threshold: int = 5
) -> EvaluationResult:
    score = exact_match(actual, expected)
    return EvaluationResult(
        overall=float(score),
        scores={"exact": score},
        passed=score >= threshold,
        feedback="Exact match" if score == 5 else "No exact match",
    )


def evaluate_relevance(
    actual: str, expected: str, *, threshold: int = 3
) -> EvaluationResult:
    score = relevance_score(actual, expected)
    return EvaluationResult(
        overall=float(score),
        scores={"relevance": score},
        passed=score >= threshold,
        feedback="Deterministic token-relevance score",
    )


def _call_maybe_async(callback: Callable[..., Any], *args: Any) -> Any:
    result = callback(*args)
    if inspect.isawaitable(result):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(result)
        raise RuntimeError("Async LLM judge callbacks require async evaluation")
    return result


def _parse_judge_score(judged: Any) -> int:
    if isinstance(judged, int):
        score = judged
    elif isinstance(judged, str):
        stripped = judged.strip()
        if stripped in {"1", "2", "3", "4", "5"}:
            score = int(stripped)
        else:
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict) or "score" not in parsed:
                raise ValueError("LLM judge must return a score field")
            score = int(parsed["score"])
    else:
        raise ValueError("Unsupported LLM judge response type")
    if score < 1 or score > 5:
        raise ValueError("LLM judge score must be between 1 and 5")
    return score


def evaluate_rubric(
    card: RubricCard,
    output: str,
    reference: str = "",
    *,
    llm_judge: Callable[..., Any] | None = None,
    threshold: float = 3.0,
) -> EvaluationResult:
    """Score rubric criteria 1-5, optionally using an LLM judge callback."""
    scores: dict[str, int] = {}
    feedback: list[str] = []
    for criterion in card.criteria:
        if llm_judge is not None:
            prompt = (
                f"Score this criterion 1-5.\nCriterion: {criterion.name}\n"
                f"Description: {criterion.description}\nReference: {reference}\n"
                f"Output: {output}\n"
                "Return strict JSON: {\"score\": <integer 1-5>}."
            )
            judged = _call_maybe_async(llm_judge, prompt)
            score = _parse_judge_score(judged)
        else:
            baseline = reference or criterion.description
            if not baseline.strip():
                score = 1
            else:
                score = relevance_score(output, baseline)
        scores[criterion.name] = max(1, min(5, score))
        feedback.append(f"{criterion.name}: {scores[criterion.name]}/5")

    if not scores:
        return EvaluationResult(
            overall=1.0,
            scores={},
            passed=False,
            feedback="Rubric has no criteria",
        )
    total_weight = sum(c.weight for c in card.criteria)
    overall = (
        sum(scores[c.name] * c.weight for c in card.criteria) / total_weight
        if total_weight > 0
        else sum(scores.values()) / len(scores)
    )
    return EvaluationResult(
        overall=round(overall, 4),
        scores=scores,
        passed=overall >= threshold,
        feedback="; ".join(feedback),
    )


class EvaluationRunner:
    """Convenience runner for exact and relevance evaluations."""

    def __init__(self, llm_judge: Callable[..., Any] | None = None) -> None:
        self.llm_judge = llm_judge

    def exact(self, actual: str, expected: str, **kwargs: Any) -> EvaluationResult:
        return evaluate_exact(actual, expected, **kwargs)

    def relevance(self, actual: str, expected: str, **kwargs: Any) -> EvaluationResult:
        return evaluate_relevance(actual, expected, **kwargs)

    def rubric(
        self,
        card: RubricCard,
        output: str,
        reference: str = "",
        **kwargs: Any,
    ) -> EvaluationResult:
        return evaluate_rubric(
            card,
            output,
            reference,
            llm_judge=kwargs.pop("llm_judge", self.llm_judge),
            **kwargs,
        )


def run_evaluation(
    actual: str,
    expected: str,
    *,
    mode: str = "exact",
    rubric: RubricCard | None = None,
    llm_judge: Callable[..., Any] | None = None,
) -> EvaluationResult:
    if rubric is not None:
        return evaluate_rubric(rubric, actual, expected, llm_judge=llm_judge)
    if mode == "relevance":
        return evaluate_relevance(actual, expected)
    return evaluate_exact(actual, expected)


Rubric = RubricCard
Card = RubricCard
