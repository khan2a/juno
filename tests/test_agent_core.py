import asyncio
from dataclasses import dataclass

from juno.agent import Agent
from juno.llm import LlmRequest, LlmResponse, build_messages
from juno.memory.session import JsonFileSessionStore
from juno.models import Message, ToolCall, ToolResult
from juno.tools.base import tool


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    async def generate(self, request):
        response = next(self.responses)
        if callable(response):
            return response(request)
        return response


class Callback:
    def __init__(self):
        self.events = []

    def on_event(self, agent, context, event):
        self.events.append(event.kind)

    def on_tool_complete(self, agent, context, call, result, latency):
        self.events.append(("tool", call.name, result.status, latency >= 0))


class SessionStore:
    def __init__(self):
        self.sessions = {}

    def load(self, session_id):
        return self.sessions.get(session_id)

    def save(self, session):
        self.sessions[session.id] = session


def test_react_loop_executes_tool_and_observes_result():
    @tool
    def double(value: int) -> int:
        """Double a value."""
        return value * 2

    callback = Callback()
    model = ScriptedModel(
        [
            LlmResponse(
                content=[
                    ToolCall(
                        tool_call_id="call-1", name="double", arguments={"value": 4}
                    )
                ]
            ),
            lambda request: LlmResponse(
                content=[
                    Message(
                        role="assistant",
                        content=str(
                            next(
                                item.content[0]
                                for item in request.contents
                                if isinstance(item, ToolResult)
                            )
                        ),
                    )
                ]
            ),
        ]
    )

    result = asyncio.run(Agent(model, tools=[double], callbacks=[callback]).run("go"))

    assert result.output == "8"
    assert [item.kind for item in result.context.events] == [
        "input",
        "think",
        "observe",
        "think",
    ]
    assert ("tool", "double", "success", True) in callback.events


def test_retriever_context_is_added_to_llm_request():
    @dataclass
    class Document:
        id: str
        text: str
        metadata: dict

    captured = {}

    async def generate(request):
        captured["request"] = request
        return LlmResponse(content=[Message(role="assistant", content="done")])

    class Model:
        async def generate(self, request):
            return await generate(request)

    result = asyncio.run(
        Agent(
            Model(),
            retriever=lambda query: [
                Document("doc-1", f"knowledge for {query}", {"source": "guide"})
            ],
        ).run("question")
    )

    assert result.output == "done"
    assert "doc-1" in captured["request"].instructions[-1]
    assert "guide" in captured["request"].instructions[-1]


def test_session_and_state_are_restored_and_checkpointed():
    store = SessionStore()
    first = ScriptedModel(
        [LlmResponse(content=[Message(role="assistant", content="remembered")])]
    )
    asyncio.run(Agent(first, session_store=store).run("first", session_id="chat-1"))
    second = ScriptedModel(
        [LlmResponse(content=[Message(role="assistant", content="continued")])]
    )
    continued = asyncio.run(
        Agent(second, session_store=store).run("next", session_id="chat-1")
    )

    restored_user_messages = [
        item.content
        for event in continued.context.events
        for item in event.content
        if isinstance(item, Message) and item.role == "user"
    ]
    assert restored_user_messages == ["first", "next"]
    assert continued.status == "completed"


def test_user_profile_and_model_identity_are_in_later_requests():
    class Model:
        model = "provider/model-id"

        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            return LlmResponse(content=[Message(role="assistant", content="ok")])

    model = Model()
    agent = Agent(model)
    first = asyncio.run(agent.run("my name is Jason"))
    asyncio.run(agent.run("what is my name", context=first.context))

    instructions = "\n".join(model.requests[1].instructions)
    assert "- name: Jason" in instructions
    assert "provider/model-id" in instructions


def test_specialization_mode_is_inferred_and_injected():
    class Model:
        def __init__(self):
            self.requests = []

        async def generate(self, request):
            self.requests.append(request)
            return LlmResponse(content=[Message(role="assistant", content="ok")])

    model = Model()
    agent = Agent(model)

    asyncio.run(agent.run("Please review this Python code and suggest a refactor"))
    code_instructions = "\n".join(model.requests[-1].instructions)
    assert "Specialization mode: code suggestion." in code_instructions

    asyncio.run(agent.run("Solve this GAIA benchmark task id: abc123"))
    gaia_instructions = "\n".join(model.requests[-1].instructions)
    assert "Specialization mode: GAIA-style task solving." in gaia_instructions


def test_json_session_store_preserves_react_events(tmp_path):
    store = JsonFileSessionStore(tmp_path)
    first = ScriptedModel(
        [LlmResponse(content=[Message(role="assistant", content="hello")])]
    )
    asyncio.run(Agent(first, session_store=store).run("first", session_id="chat-1"))

    second = ScriptedModel(
        [LlmResponse(content=[Message(role="assistant", content="again")])]
    )
    result = asyncio.run(
        Agent(second, session_store=store).run("next", session_id="chat-1")
    )

    assert [event.kind for event in result.context.events] == [
        "input",
        "think",
        "input",
        "think",
    ]


def test_parallel_tools_finish_in_parallel():
    started = asyncio.Event()
    finished = 0

    @tool
    async def wait_for_peer(value: int) -> int:
        nonlocal finished
        finished += 1
        if finished == 2:
            started.set()
        await asyncio.wait_for(started.wait(), 0.2)
        return value

    model = ScriptedModel(
        [
            LlmResponse(
                content=[
                    ToolCall(
                        tool_call_id="a", name="wait_for_peer", arguments={"value": 1}
                    ),
                    ToolCall(
                        tool_call_id="b", name="wait_for_peer", arguments={"value": 2}
                    ),
                ]
            ),
            LlmResponse(content=[Message(role="assistant", content="done")]),
        ]
    )

    result = asyncio.run(Agent(model, tools=[wait_for_peer]).run("parallel"))
    assert result.output == "done"
    assert finished == 2


def test_run_stream_uses_backend_streaming_path():
    class StreamingModel:
        def __init__(self):
            self.called_stream = False

        async def generate(self, request):
            return LlmResponse(content=[Message(role="assistant", content="fallback")])

        async def generate_stream(self, request, *, on_text_delta=None):
            self.called_stream = True
            chunks = ["hello", " ", "world"]
            if on_text_delta is not None:
                for chunk in chunks:
                    on_text_delta(chunk)
            return LlmResponse(content=[Message(role="assistant", content="hello world")])

    streamed = []
    model = StreamingModel()
    result = asyncio.run(
        Agent(model).run_stream(
            "say hello",
            on_text_delta=streamed.append,
        )
    )

    assert model.called_stream is True
    assert "".join(streamed) == "hello world"
    assert result.output == "hello world"


def test_user_message_embeds_image_content():
    class Model:
        async def generate(self, request):
            messages = build_messages(request)
            user_message = next(
                item for item in messages if item["role"] == "user"
            )
            assert user_message["content"] == [
                {"type": "text", "text": "explain this"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
            ]
            return LlmResponse(content=[Message(role="assistant", content="diagram")])

    result = asyncio.run(
        Agent(Model()).run(
            "explain this",
            image_urls=["data:image/png;base64,abc"],
        )
    )

    assert result.output == "diagram"


def test_build_messages_skips_orphan_tool_results():
    messages = build_messages(
        LlmRequest(
            contents=[
                Message(role="user", content="hello"),
                ToolResult(
                    tool_call_id="missing",
                    name="recall",
                    status="success",
                    content=["x"],
                ),
            ]
        )
    )

    assert [item["role"] for item in messages] == ["user"]
