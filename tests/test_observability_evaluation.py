import json
import threading

import pytest

from juno.config import JunoSettings
from juno.evaluation import (
    EvaluationRunner,
    RubricCard,
    RubricCriterion,
    evaluate_exact,
    evaluate_relevance,
)
from juno.observability import Telemetry


def test_metrics_are_thread_safe(tmp_path):
    telemetry = Telemetry(trace_path=tmp_path / "trace.jsonl")

    def update():
        for _ in range(100):
            telemetry.record_request()
            telemetry.record_api_call()
            telemetry.record_tokens(2)

    threads = [threading.Thread(target=update) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    snapshot = telemetry.snapshot()
    assert snapshot.requests == 400
    assert snapshot.api_calls == 400
    assert snapshot.tokens == 800


def test_spans_events_and_jsonl_export(tmp_path):
    telemetry = Telemetry()
    with telemetry.span("unit-test", attributes={"case": 1}):
        telemetry.record_event("evaluated", result="passed")
        telemetry.record_error()
    exported = telemetry.export_jsonl(tmp_path / "traces.jsonl")
    lines = exported.read_text(encoding="utf-8").splitlines()

    assert lines
    records = [json.loads(line) for line in lines]
    assert any(record["kind"] == "span_start" for record in records)
    assert any(record["kind"] == "span_end" for record in records)
    assert telemetry.snapshot().errors == 1


def test_exact_evaluation_is_normalized():
    result = evaluate_exact("  Paris, France\n", "paris, france")
    assert result.overall == 5
    assert result.passed
    assert evaluate_exact("Paris", "London").overall == 1


def test_relevance_and_rubric_evaluation():
    result = evaluate_relevance(
        "Paris is the capital of France",
        "France has Paris as its capital",
    )
    assert result.overall >= 3
    assert 1 <= result.overall <= 5

    card = RubricCard(
        name="answer",
        criteria=(
            RubricCriterion("accuracy", "The answer is accurate", weight=2),
            RubricCriterion("brevity", "The answer is brief", weight=1),
        ),
    )
    judged = EvaluationRunner(llm_judge=lambda _prompt: "5").rubric(
        card, "A short accurate answer"
    )
    assert judged.scores == {"accuracy": 5, "brevity": 5}
    assert judged.overall == 5


def test_rubric_without_llm_judge_scores_unrelated_output_low():
    card = RubricCard(
        name="answer",
        criteria=(RubricCriterion("accuracy", "Answer must discuss Paris"),),
    )
    result = EvaluationRunner().rubric(card, "banana smoothie recipe")
    assert result.scores["accuracy"] <= 2


def test_rubric_llm_judge_requires_strict_score_range():
    card = RubricCard(
        name="answer",
        criteria=(RubricCriterion("accuracy", "Answer must discuss Paris"),),
    )
    with pytest.raises(ValueError):
        EvaluationRunner(llm_judge=lambda _prompt: '{"score": 10}').rubric(
            card, "Paris"
        )


def test_environment_settings(monkeypatch):
    monkeypatch.setenv("JUNO_MODEL", "anthropic/claude-3")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("JUNO_TRACE_PATH", "trace.jsonl")

    settings = JunoSettings.from_env()
    assert settings.model == "anthropic/claude-3"
    assert settings.trace_path == "trace.jsonl"
    assert settings.has_model_key()
