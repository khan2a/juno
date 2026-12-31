import pytest

from juno.memory import ContextOptimizer, JsonFileSessionStore, LongTermMemory, Session
from juno.models import Event, Message, ToolCall, ToolResult
from juno.rag import RAG, Document, VectorStore


def test_session_store_round_trip_and_traversal(tmp_path):
    store = JsonFileSessionStore(tmp_path)
    session = Session(
        id="session-1",
        events=[{"role": "user", "content": "hello"}],
        state={"step": 1},
        metadata={"name": "test"},
    )

    store.save(session)

    assert store.load("session-1") == store.load("session-1")
    assert len(store.list()) == 1
    with pytest.raises(ValueError):
        store.load("../outside")


def test_long_term_memory_save_search_delete(tmp_path):
    memory = LongTermMemory(tmp_path / "memory.sqlite")
    memory.save("fact-1", "The project uses Python", {"topic": "stack"})

    results = memory.search("Python")

    assert results
    assert results[0]["id"] == "fact-1"
    assert results[0]["metadata"]["topic"] == "stack"
    assert memory.delete("fact-1")
    assert memory.search("Python") == []
    memory.close()


class DeterministicEmbeddings:
    def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [1.0 if "python" in lowered else 0.0, 1.0 if "rag" in lowered else 0.0]
            )
        return vectors


def test_rag_vector_search_persistence_and_citations(tmp_path):
    path = tmp_path / "rag.json"
    provider = DeterministicEmbeddings()
    store = VectorStore(provider, path)
    store.add(Document(id="doc-1", text="Python RAG guide"))

    results = store.search([1.0, 1.0], top_k=1)
    assert results[0]["id"] == "doc-1"

    rag = RAG(provider)
    rag.add(Document(id="doc-2", text="Python RAG in practice"))
    retrieved = rag.retrieve("Python RAG", top_k=1)
    assert rag.citations(retrieved)[0]["id"] == "doc-2"

    restored = VectorStore(provider, path)
    assert restored.documents["doc-1"].text == "Python RAG guide"


def test_vector_store_keyword_fallback():
    store = VectorStore()
    store.add(Document(id="a", text="red apples"))
    store.add(Document(id="b", text="blue berries"))

    results = store.search("apples", top_k=1)

    assert results[0]["id"] == "a"


def test_context_optimizer_preserves_recent_and_summarizes():
    optimizer = ContextOptimizer(chars_per_token=4)
    events = [f"event-{i}-" + ("x" * 20) for i in range(5)]

    result = optimizer.optimize(
        events,
        token_budget=20,
        summarize=lambda removed: "older events",
    )

    assert "event-4" in result[-1]
    assert result[0]["content"] == "Summary: older events"


def test_context_optimizer_never_drops_latest_event():
    optimizer = ContextOptimizer(chars_per_token=4)
    events = ["small", "x" * 1000]

    result = optimizer.optimize(events, token_budget=1)

    assert result == [events[-1]]


def test_context_optimizer_keeps_tool_pair_and_pins_first_user():
    optimizer = ContextOptimizer(chars_per_token=4)
    events = [
        Event(
            execution_id="e1",
            author="user",
            kind="input",
            content=[Message(role="user", content="my original task")],
        ),
        Event(
            execution_id="e1",
            author="juno",
            kind="think",
            content=[
                ToolCall(
                    tool_call_id="t1",
                    name="recall",
                    arguments={"query": "task"},
                )
            ],
        ),
        Event(
            execution_id="e1",
            author="juno",
            kind="observe",
            content=[
                ToolResult(
                    tool_call_id="t1",
                    name="recall",
                    status="success",
                    content=["result"],
                )
            ],
        ),
    ]

    kept = optimizer.optimize(events, token_budget=1)
    kept_kinds = [event.kind for event in kept]

    assert kept_kinds == ["input", "think", "observe"]
