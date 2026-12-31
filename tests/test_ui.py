from juno.config import JunoSettings
from juno.ui import (
    _attachment_paths,
    _compose_prompt,
    _image_data_urls,
    _read_attachment,
    _sandbox_context_note,
    _selected_files_text,
    _status_badge,
    _ui_auth,
)


def test_read_attachment_includes_text_content(tmp_path):
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello from attachment", encoding="utf-8")

    text = _read_attachment(str(file_path))

    assert "[attachment: note.txt]" in text
    assert "hello from attachment" in text


def test_read_attachment_handles_binary_files(tmp_path):
    file_path = tmp_path / "image.png"
    file_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    text = _read_attachment(str(file_path))

    assert "[binary attachment: image.png" in text


def test_compose_prompt_merges_message_and_attachments(tmp_path):
    file_path = tmp_path / "snippet.py"
    file_path.write_text("print('hi')", encoding="utf-8")

    prompt = _compose_prompt("Please review", [str(file_path)])

    assert prompt.startswith("Please review")
    assert "Attached files" in prompt
    assert "snippet.py" in prompt


def test_ui_runtime_recreates_runtime_on_model_or_sandbox_change(monkeypatch):
    import juno.ui as ui_module

    created = []

    class DummyTelemetry:
        def __init__(self):
            self._records = []

        def snapshot(self):
            class Snapshot:
                requests = 0
                api_calls = 0
                tokens = 0
                errors = 0
                task_latency_seconds = 0.0
                task_latency_count = 0

            return Snapshot()

        def trace_records(self):
            return list(self._records)

    class DummyRuntime:
        def __init__(self, marker):
            self.marker = marker
            self.closed = False
            self.telemetry = DummyTelemetry()

        def close(self):
            self.closed = True

    def fake_create_juno(settings):
        created.append((settings.model, settings.sandbox))
        return DummyRuntime(marker=len(created))

    monkeypatch.setattr(ui_module, "create_juno", fake_create_juno)
    runner = ui_module._UiRuntime(
        JunoSettings(model="gpt-5.4-nano", sandbox="none", api_key="offline")
    )
    try:
        first = runner.runtime_for("gpt-5.4-nano", "none")
        second = runner.runtime_for("gpt-5.4-nano", "none")
        switched = runner.runtime_for("gpt-5.4-nano", "local")

        assert first is second
        assert switched is not first
        assert created == [("gpt-5.4-nano", "none"), ("gpt-5.4-nano", "local")]
        assert first.closed is True
    finally:
        runner.close()


def test_ui_runtime_preserves_metrics_after_runtime_switch(monkeypatch):
    import juno.ui as ui_module

    class DummyTelemetry:
        def __init__(self, requests):
            self._requests = requests

        def snapshot(self):
            class Snapshot:
                requests = 0
                api_calls = 0
                tokens = 0
                errors = 0
                task_latency_seconds = 0.0
                task_latency_count = 0

            snap = Snapshot()
            snap.requests = self._requests
            return snap

        def trace_records(self):
            return [{"kind": "request", "count": self._requests}]

    class DummyRuntime:
        def __init__(self, requests):
            self.telemetry = DummyTelemetry(requests)

        def close(self):
            return None

    request_counts = iter([3, 5])
    monkeypatch.setattr(
        ui_module,
        "create_juno",
        lambda settings: DummyRuntime(next(request_counts)),
    )
    runner = ui_module._UiRuntime(
        JunoSettings(model="gpt-5.4-nano", sandbox="none", api_key="offline")
    )
    try:
        runner.runtime_for("gpt-5.4-nano", "none")
        runner.runtime_for("gpt-5.4-nano", "local")
        metrics = runner.metrics()
        assert metrics["requests"] == 8
        assert len(runner.trace_records()) == 2
    finally:
        runner.close()


def test_ui_runtime_defers_switch_while_run_is_active(monkeypatch):
    import juno.ui as ui_module

    created = []

    class DummyTelemetry:
        def snapshot(self):
            class Snapshot:
                requests = 0
                api_calls = 0
                tokens = 0
                errors = 0
                task_latency_seconds = 0.0
                task_latency_count = 0

            return Snapshot()

        def trace_records(self):
            return []

    class DummyRuntime:
        def __init__(self, marker):
            self.marker = marker
            self.closed = False
            self.telemetry = DummyTelemetry()

        def close(self):
            self.closed = True

    def fake_create_juno(settings):
        created.append((settings.model, settings.sandbox))
        return DummyRuntime(len(created))

    monkeypatch.setattr(ui_module, "create_juno", fake_create_juno)
    runner = ui_module._UiRuntime(
        JunoSettings(model="gpt-5.4-nano", sandbox="none", api_key="offline")
    )
    try:
        first = runner.start_run("gpt-5.4-nano", "none")
        same_during_run = runner.runtime_for("gpt-5.4-nano", "local")
        assert same_during_run is first
        assert first.closed is False

        runner.finish_run()
        switched = runner.runtime_for("gpt-5.4-nano", "local")
        assert switched is not first
        assert first.closed is True
        assert created == [("gpt-5.4-nano", "none"), ("gpt-5.4-nano", "local")]
    finally:
        runner.close()


def test_status_badge_includes_model_and_sandbox():
    badge = _status_badge("claude-haiku-4-5", "local")
    assert "claude-haiku-4-5" in badge
    assert "local" in badge


def test_image_attachment_is_encoded_for_vision(tmp_path):
    file_path = tmp_path / "diagram.png"
    file_path.write_bytes(b"\x89PNG\r\n\x1a\npayload")

    prompt = _compose_prompt("Explain this image", [str(file_path)])
    urls = _image_data_urls([str(file_path)])

    assert prompt == "Explain this image"
    assert urls == ["data:image/png;base64,iVBORw0KGgpwYXlsb2Fk"]


def test_sandbox_context_note_reflects_mode():
    assert "active sandbox mode is 'none'" in _sandbox_context_note("none")
    assert "No code-execution sandbox is available" in _sandbox_context_note("none")
    assert "active sandbox mode is 'local'" in _sandbox_context_note("local")
    assert "execute_python tool" in _sandbox_context_note("local")


def test_selected_files_text_lists_names():
    class Upload:
        def __init__(self, name):
            self.name = name

    text = _selected_files_text([Upload("/tmp/a.png"), Upload("/tmp/b.txt")])
    assert text == "Selected: a.png, b.txt"
    assert _selected_files_text([]) == "No file selected."


def test_attachment_paths_support_gradio_shapes():
    class Upload:
        def __init__(self, path):
            self.path = path

    assert _attachment_paths("/tmp/a.png") == ["/tmp/a.png"]
    assert _attachment_paths({"path": "/tmp/b.png"}) == ["/tmp/b.png"]
    assert _attachment_paths([Upload("/tmp/c.png"), {"name": "/tmp/d.png"}]) == [
        "/tmp/c.png",
        "/tmp/d.png",
    ]


def test_ui_auth_disabled_when_credentials_not_set():
    settings = JunoSettings()
    assert _ui_auth(settings) is None


def test_ui_auth_uses_env_credentials():
    settings = JunoSettings(ui_username="admin", ui_password="secret")
    assert _ui_auth(settings) == ("admin", "secret")


def test_ui_auth_requires_both_values():
    settings = JunoSettings(ui_username="admin", ui_password=None)
    try:
        _ui_auth(settings)
    except RuntimeError as exc:
        assert "JUNO_USERNAME" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when only one credential is set")


def test_launch_ui_enables_public_share_with_supported_arguments(monkeypatch):
    import gradio as gr

    import juno.ui as ui_module

    launch_kwargs = {}

    def fake_launch(self, *args, **kwargs):
        launch_kwargs.update(kwargs)
        return self.app, "http://127.0.0.1:7860", None

    monkeypatch.setattr(gr.Blocks, "launch", fake_launch)

    ui_module.launch_ui(
        JunoSettings(api_key="offline"),
        host="127.0.0.1",
        port=7860,
    )

    assert launch_kwargs["share"] is True
    assert "server_threads" not in launch_kwargs
    assert "threaded" not in launch_kwargs
