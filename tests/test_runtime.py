import asyncio
import builtins
from types import SimpleNamespace

from juno import cli
from juno.config import JunoSettings
from juno.context import ExecutionContext
from juno.llm import LlmResponse
from juno.models import Message, ToolCall, ToolResult
from juno.runtime import create_juno


class Model:
    def __init__(self) -> None:
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return LlmResponse(
            content=[Message(role="assistant", content="ready")],
            usage_metadata={"total_tokens": 7},
        )


def test_runtime_composes_capabilities_and_records_metrics(tmp_path):
    settings = JunoSettings(
        model="local/offline",
        data_dir=str(tmp_path),
        trace_path=str(tmp_path / "traces.jsonl"),
        skills_path=str(tmp_path / "skills"),
    )
    model = Model()
    runtime = create_juno(settings, model=model)
    try:
        result = asyncio.run(runtime.run("Build a plan", session_id="integration"))

        assert result.output == "ready"
        assert {
            "create_plan",
            "complete_step",
            "reflect",
            "remember",
            "recall",
            "generate_visual",
            "draw_stock_chart",
        } <= {tool.name for tool in runtime.agent.tools}
        assert result.context.session_id == "integration"
        assert runtime.telemetry.snapshot().tokens == 7
        assert (tmp_path / "traces.jsonl").exists()
        assert (tmp_path / "sessions" / "integration.json").exists()
    finally:
        runtime.close()


def test_runtime_local_sandbox_is_explicitly_configured(tmp_path):
    runtime = create_juno(
        JunoSettings(
            model="local/offline",
            data_dir=str(tmp_path),
            sandbox="local",
        ),
        model=Model(),
    )
    try:
        assert "execute_python" in {tool.name for tool in runtime.agent.tools}
    finally:
        runtime.close()


def test_runtime_registers_web_search_when_tavily_is_configured(tmp_path):
    runtime = create_juno(
        JunoSettings(
            model="local/offline",
            data_dir=str(tmp_path),
            tavily_api_key="test-key",
        ),
        model=Model(),
    )
    try:
        assert "web_search" in {tool.name for tool in runtime.agent.tools}
        assert "time-sensitive question" in runtime.agent.instructions
    finally:
        runtime.close()


def test_runtime_configures_ollama_local_inference(tmp_path):
    settings = JunoSettings(
        model="ollama/qwen3:4b",
        api_base="http://127.0.0.1:11434",
        data_dir=str(tmp_path),
    )

    runtime = create_juno(settings)
    try:
        assert runtime.agent.model.model == "ollama_chat/qwen3:4b"
        assert runtime.agent.model.config == {"api_base": "http://127.0.0.1:11434"}
        assert settings.has_model_key()
        assert settings.litellm_model() == "ollama_chat/qwen3:4b"
        assert (
            JunoSettings(model="ollama/qwen3:4b").litellm_api_base()
            == "http://127.0.0.1:11434"
        )
    finally:
        runtime.close()


def test_runtime_configures_openai_compatible_api_key(tmp_path):
    settings = JunoSettings(
        model="openai/local-model",
        api_base="http://127.0.0.1:8080/v1",
        api_key="local-token",
        data_dir=str(tmp_path),
    )

    runtime = create_juno(settings)
    try:
        assert runtime.agent.model.model == "openai/local-model"
        assert runtime.agent.model.config == {
            "api_base": "http://127.0.0.1:8080/v1",
            "api_key": "local-token",
        }
    finally:
        runtime.close()


def test_chat_reuses_one_runtime_and_session(monkeypatch, capsys):
    calls = []

    class ChatRuntime:
        async def run(self, prompt, *, session_id=None):
            calls.append((prompt, session_id))
            return SimpleNamespace(output=f"reply:{prompt}")

        async def aclose(self):
            calls.append(("closed", None))

    runtime = ChatRuntime()
    monkeypatch.setattr("juno.runtime.create_juno", lambda settings: runtime)
    prompts = iter(["", "first", "second", "/exit"])
    monkeypatch.setattr(builtins, "input", lambda _prompt: next(prompts))

    status = asyncio.run(
        cli._chat(JunoSettings(model="local/offline", api_key="offline"))
    )

    assert status == 0
    assert calls[0][1] == calls[1][1]
    assert calls[0][0] == "first"
    assert calls[1][0] == "second"
    assert calls[-1] == ("closed", None)
    assert "reply:first" in capsys.readouterr().out


def test_ui_command_launches_web_ui(monkeypatch):
    launched = {}

    def fake_launch(settings, *, host, port):
        launched["model"] = settings.model
        launched["host"] = host
        launched["port"] = port

    monkeypatch.setattr("juno.ui.launch_ui", fake_launch)
    monkeypatch.setenv("JUNO_MODEL", "local/offline")
    monkeypatch.setenv("JUNO_API_KEY", "offline")

    status = cli.main(["ui", "--host", "0.0.0.0", "--port", "8899"])

    assert status == 0
    assert launched == {"model": "local/offline", "host": "0.0.0.0", "port": 8899}


def test_local_sandbox_tool_executes_python(tmp_path):
    class SandboxToolModel:
        def __init__(self):
            self.calls = 0

        async def generate(self, request):
            if self.calls == 0:
                self.calls += 1
                return LlmResponse(
                    content=[
                        ToolCall(
                            tool_call_id="sandbox-1",
                            name="execute_python",
                            arguments={"code": "print(2+3)"},
                        )
                    ]
                )
            tool_result = next(
                item for item in request.contents if isinstance(item, ToolResult)
            )
            return LlmResponse(
                content=[Message(role="assistant", content=str(tool_result.content[0]))]
            )

    runtime = create_juno(
        JunoSettings(
            model="local/offline",
            data_dir=str(tmp_path),
            sandbox="local",
        ),
        model=SandboxToolModel(),
    )
    try:
        result = asyncio.run(runtime.run("run python"))
        output = str(result.output)
        assert "'stdout': '5" in output or '"stdout": "5' in output
        assert "execute_python" in {tool.name for tool in runtime.agent.tools}
    finally:
        runtime.close()


def test_recall_cache_is_invalidated_after_remember(tmp_path):
    runtime = create_juno(
        JunoSettings(
            model="local/offline",
            data_dir=str(tmp_path),
        ),
        model=Model(),
    )
    try:
        context = ExecutionContext()
        recall_before = asyncio.run(
            runtime.agent.registry.execute(
                "recall",
                context,
                {"query": "python", "limit": 5},
            )
        )
        assert recall_before == []

        asyncio.run(
            runtime.agent.registry.execute(
                "remember",
                context,
                {"fact": "python fact", "source": "test"},
            )
        )
        recall_after = asyncio.run(
            runtime.agent.registry.execute(
                "recall",
                context,
                {"query": "python", "limit": 5},
            )
        )
        assert recall_after
    finally:
        runtime.close()


def test_delegate_tool_schema_hides_internal_sub_agent(tmp_path):
    class DelegateModel:
        async def generate(self, request):
            return LlmResponse(content=[Message(role="assistant", content="ok")])

    sub_runtime = create_juno(
        JunoSettings(model="local/offline", data_dir=str(tmp_path / "sub")),
        model=DelegateModel(),
    )
    sub_agent = sub_runtime.agent

    runtime = create_juno(
        JunoSettings(model="local/offline", data_dir=str(tmp_path / "main")),
        model=DelegateModel(),
        sub_agents=[sub_agent],
    )
    try:
        delegate = next(
            tool
            for tool in runtime.agent.tools
            if tool.name == f"delegate_{sub_agent.name}"
        )
        properties = delegate.tool_definition["function"]["parameters"]["properties"]
        assert "_sub_agent" not in properties
        assert "task" in properties
    finally:
        runtime.close()
        sub_runtime.close()
