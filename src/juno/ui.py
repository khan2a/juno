"""Web UI for Juno."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import queue
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from juno.config import JunoSettings
from juno.runtime import Juno, create_juno

_SUPPORTED_MODELS = ("gpt-5.4-nano", "claude-haiku-4-5")
_SUPPORTED_SANDBOXES = ("none", "local", "e2b")
_MAX_ATTACHMENT_CHARS = 8_000
_MAX_IMAGE_BYTES = 10_000_000
_TRACE_PREVIEW_LIMIT = 40

_UI_CSS = """
body {
    background:
        radial-gradient(circle at 10% 0%, rgba(99, 102, 241, .18), transparent 28rem),
        radial-gradient(circle at 100% 10%, rgba(14, 165, 233, .10), transparent 24rem),
        #080a0f !important;
}
.gradio-container {
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 18px 22px 10px !important;
}
#juno-header {
    margin: 0 0 12px;
    padding: 2px 2px 10px;
}
#juno-header h1 {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin: 0;
    font-size: 26px;
    letter-spacing: -.03em;
}
#juno-header p {
    margin: 3px 0 0;
    color: #9299a8;
    font-size: 13px;
}
#chat-shell, #telemetry-shell {
    min-height: 650px;
    border: 1px solid rgba(148, 163, 184, .16);
    background: rgba(17, 20, 28, .9);
    border-radius: 18px;
    padding: 16px;
    box-shadow: 0 18px 55px rgba(0, 0, 0, .22);
}
#telemetry-shell {
    background: rgba(11, 13, 19, .92);
}
#status-badge {
    display: inline-flex;
    align-items: center;
    width: fit-content;
    margin-bottom: 9px;
    padding: 7px 10px;
    border: 1px solid rgba(99, 102, 241, .3);
    border-radius: 999px;
    background: rgba(99, 102, 241, .1);
    color: #c7d2fe;
    font-size: 12px;
}
#status-badge p { margin: 0; }
#status-badge code { color: #e0e7ff; }
#chatbot {
    border-radius: 12px !important;
    overflow: hidden !important;
}
#chatbot .bubble {
    border-radius: 14px !important;
    border: 1px solid rgba(148, 163, 184, .12);
}
#composer textarea {
    min-height: 72px !important;
    border-radius: 12px !important;
}
#attach-zone {
    min-width: 180px;
    border-radius: 12px;
}
#attach-zone button.upload-container {
    min-height: 56px !important;
    height: 56px !important;
    justify-content: center !important;
}
#attach-zone button.upload-container.hide {
    display: flex !important;
    opacity: .8;
}
#attach-zone [data-testid="upload-text"] {
    display: flex !important;
    align-items: center;
    justify-content: center;
    gap: 8px;
    font-size: 13px;
}
#attach-zone [data-testid="upload-icon"],
#attach-zone .or {
    display: none !important;
}
#attach-zone .file-preview {
    display: block !important;
    margin-top: 6px;
    padding: 6px 8px;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, .14);
    background: rgba(15, 23, 42, .62);
    max-height: 92px !important;
    overflow: auto;
}
#selected-files {
    margin-top: 6px;
    color: #aab4c8;
    font-size: 12px;
}
#selected-files p {
    margin: 0;
    white-space: pre-wrap;
}
#attach-zone .file-preview button,
#attach-zone .file-preview [role="button"] {
    min-height: auto !important;
    height: auto !important;
}
#send-button {
    min-width: 112px;
    min-height: 48px;
    border-radius: 12px !important;
}
#settings-button {
    border-radius: 12px !important;
}
#metrics {
    margin: 8px 0 14px;
    padding: 12px 14px;
    border: 1px solid rgba(148, 163, 184, .12);
    border-radius: 12px;
    background: rgba(255, 255, 255, .025);
}
#metrics ul {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 14px;
    margin: 0;
    padding: 0;
    list-style: none;
}
#metrics li { color: #aab1bf; font-size: 12px; }
#metrics code { color: #f8fafc; }
#traces textarea, #logs textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-size: 11px !important;
    line-height: 1.55 !important;
    color: #a9b7ca !important;
    background: #080a0e !important;
}
#settings-panel {
    margin: 6px 0 0;
    padding: 10px;
    border: 1px solid rgba(148, 163, 184, .14);
    border-radius: 12px;
    background: rgba(255, 255, 255, .025);
}
footer { opacity: .55; }
@media (max-width: 980px) {
    .gradio-container { padding: 10px !important; }
    #chat-shell, #telemetry-shell { min-height: auto; }
    #telemetry-shell { margin-top: 12px; }
}
"""


def _status_badge(model: str, sandbox: str) -> str:
    return f"**Model** `{model}`  ·  **Sandbox** `{sandbox}`"


def _read_attachment(path: str) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return f"[missing attachment: {file_path.name}]"
    mime, _encoding = mimetypes.guess_type(str(file_path))
    if mime and not mime.startswith("text/"):
        size = file_path.stat().st_size
        return f"[binary attachment: {file_path.name}, mime={mime}, size_bytes={size}]"
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        size = file_path.stat().st_size
        return f"[non-utf8 attachment: {file_path.name}, size_bytes={size}]"
    trimmed = content[:_MAX_ATTACHMENT_CHARS]
    if len(content) > _MAX_ATTACHMENT_CHARS:
        trimmed += "\n...[truncated]"
    return f"[attachment: {file_path.name}]\n{trimmed}"


def _compose_prompt(message: str, files: list[str] | None) -> str:
    if not files:
        return message.strip()
    parts = [message.strip()]
    attachments = [
        _read_attachment(path)
        for path in files
        if path and not (mimetypes.guess_type(path)[0] or "").startswith("image/")
    ]
    if attachments:
        parts.extend(["\n\nAttached files:\n", *attachments])
    return "\n\n".join(part for part in parts if part)


def _sandbox_context_note(sandbox: str) -> str:
    if sandbox == "none":
        return (
            "Runtime context: active sandbox mode is 'none'. "
            "No code-execution sandbox is available for this turn."
        )
    return (
        f"Runtime context: active sandbox mode is '{sandbox}'. "
        "Code execution is available via the execute_python tool."
    )


def _selected_files_text(attachments: list[Any] | None) -> str:
    names = [Path(path).name for path in _attachment_paths(attachments)]
    if not names:
        return "No file selected."
    return "Selected: " + ", ".join(names)


def _attachment_paths(attachments: Any) -> list[str]:
    if attachments is None:
        return []
    if isinstance(attachments, (str, Path)):
        return [str(attachments)]
    if isinstance(attachments, dict):
        for key in ("path", "name"):
            value = attachments.get(key)
            if isinstance(value, str):
                return [value]
        return []
    paths: list[str] = []
    if isinstance(attachments, list):
        for item in attachments:
            paths.extend(_attachment_paths(item))
        return paths
    for key in ("name", "path"):
        value = getattr(attachments, key, None)
        if isinstance(value, str):
            return [value]
    return []


def _image_data_urls(files: list[str] | None) -> list[str]:
    urls = []
    for path in files or []:
        file_path = Path(path)
        mime, _encoding = mimetypes.guess_type(str(file_path))
        if not mime or not mime.startswith("image/"):
            continue
        if not file_path.exists():
            continue
        if file_path.stat().st_size > _MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image '{file_path.name}' exceeds the {_MAX_IMAGE_BYTES // 1_000_000} MB limit."
            )
        encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
        urls.append(f"data:{mime};base64,{encoded}")
    return urls


def _metrics_block(snapshot: dict[str, int | float]) -> str:
    average_latency = (
        float(snapshot["task_latency_seconds"]) / int(snapshot["task_latency_count"])
        if int(snapshot["task_latency_count"])
        else 0.0
    )
    return (
        f"- Requests: `{int(snapshot['requests'])}`\n"
        f"- API calls: `{int(snapshot['api_calls'])}`\n"
        f"- Tokens: `{int(snapshot['tokens'])}`\n"
        f"- Errors: `{int(snapshot['errors'])}`\n"
        f"- Total latency (s): `{float(snapshot['task_latency_seconds']):.3f}`\n"
        f"- Avg latency (s): `{average_latency:.3f}`"
    )


def _trace_and_log_blocks(records: list[dict[str, Any]]) -> tuple[str, str]:
    traces = records[-_TRACE_PREVIEW_LIMIT:]
    trace_lines = [
        json.dumps(
            {
                "kind": record.get("kind"),
                "name": record.get("name"),
                "timestamp": record.get("timestamp"),
                "attributes": record.get("attributes"),
            },
            default=str,
        )
        for record in traces
    ]
    log_lines = [
        json.dumps(
            {
                "level": record.get("level"),
                "message": record.get("message"),
                "timestamp": record.get("timestamp"),
                "attributes": record.get("attributes"),
            },
            default=str,
        )
        for record in records
        if record.get("kind") == "log"
    ]
    return (
        "\n".join(trace_lines) or "No traces yet.",
        "\n".join(log_lines) or "No logs yet.",
    )


def _ui_auth(settings: JunoSettings) -> tuple[str, str] | None:
    username = (settings.ui_username or "").strip()
    password = (settings.ui_password or "").strip()
    if not username and not password:
        return None
    if not username or not password:
        raise RuntimeError(
            "UI authentication requires both JUNO_USERNAME and JUNO_PASSWORD to be set."
        )
    return username, password


class _UiRuntime:
    def __init__(self, base_settings: JunoSettings) -> None:
        self._settings = base_settings
        self._runtime: Juno | None = None
        self._model: str | None = None
        self._sandbox: str | None = None
        self._lock = threading.RLock()
        self._active_runs = 0
        self._pending_selection: tuple[str, str] | None = None
        self._archived_records: list[dict[str, Any]] = []
        self._archived_metrics = {
            "requests": 0,
            "api_calls": 0,
            "tokens": 0,
            "errors": 0,
            "task_latency_seconds": 0.0,
            "task_latency_count": 0,
        }
        self.session_id = f"ui-{uuid.uuid4().hex}"

    def _archive_current_runtime(self) -> None:
        if self._runtime is None:
            return
        snapshot = self._runtime.telemetry.snapshot()
        self._archived_metrics["requests"] += snapshot.requests
        self._archived_metrics["api_calls"] += snapshot.api_calls
        self._archived_metrics["tokens"] += snapshot.tokens
        self._archived_metrics["errors"] += snapshot.errors
        self._archived_metrics["task_latency_seconds"] += snapshot.task_latency_seconds
        self._archived_metrics["task_latency_count"] += snapshot.task_latency_count
        self._archived_records.extend(self._runtime.telemetry.trace_records())

    def _switch_runtime(self, model: str, sandbox: str) -> Juno:
        if self._runtime is not None:
            self._archive_current_runtime()
            self._runtime.close()
        settings = replace(self._settings, model=model, sandbox=sandbox)
        self._runtime = create_juno(settings)
        self._model = model
        self._sandbox = sandbox
        return self._runtime

    def _ensure_selection(self, model: str, sandbox: str) -> Juno:
        if self._runtime is None or self._model != model or self._sandbox != sandbox:
            if self._active_runs > 0 and self._runtime is not None:
                self._pending_selection = (model, sandbox)
                return self._runtime
            self._pending_selection = None
            return self._switch_runtime(model, sandbox)
        return self._runtime

    def metrics(self) -> dict[str, int | float]:
        with self._lock:
            current = (
                None if self._runtime is None else self._runtime.telemetry.snapshot()
            )
        return {
            "requests": self._archived_metrics["requests"]
            + (0 if current is None else current.requests),
            "api_calls": self._archived_metrics["api_calls"]
            + (0 if current is None else current.api_calls),
            "tokens": self._archived_metrics["tokens"]
            + (0 if current is None else current.tokens),
            "errors": self._archived_metrics["errors"]
            + (0 if current is None else current.errors),
            "task_latency_seconds": self._archived_metrics["task_latency_seconds"]
            + (0.0 if current is None else current.task_latency_seconds),
            "task_latency_count": self._archived_metrics["task_latency_count"]
            + (0 if current is None else current.task_latency_count),
        }

    def trace_records(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._runtime is None:
                return list(self._archived_records)
            return [*self._archived_records, *self._runtime.telemetry.trace_records()]

    def runtime_for(self, model: str, sandbox: str) -> Juno:
        with self._lock:
            return self._ensure_selection(model, sandbox)

    def start_run(self, model: str, sandbox: str) -> Juno:
        with self._lock:
            runtime = self._ensure_selection(model, sandbox)
            self._active_runs += 1
            return runtime

    def finish_run(self) -> None:
        with self._lock:
            if self._active_runs > 0:
                self._active_runs -= 1
            if self._active_runs == 0 and self._pending_selection is not None:
                model, sandbox = self._pending_selection
                if self._model != model or self._sandbox != sandbox:
                    self._switch_runtime(model, sandbox)
                self._pending_selection = None

    def close(self) -> None:
        with self._lock:
            if self._runtime is not None:
                self._archive_current_runtime()
                self._runtime.close()
                self._runtime = None


def launch_ui(
    settings: JunoSettings | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> None:
    settings = settings or JunoSettings.from_env()
    auth = _ui_auth(settings)
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio is required for the UI. Install with: uv sync --extra ui"
        ) from exc

    runner = _UiRuntime(settings)

    def _toggle_model_picker(is_open: bool) -> tuple[bool, Any]:
        next_state = not is_open
        return next_state, gr.update(visible=next_state)

    def _refresh_panel(model: str, sandbox: str) -> tuple[str, str, str, str]:
        runner.runtime_for(model, sandbox)
        metrics = _metrics_block(runner.metrics())
        traces, logs = _trace_and_log_blocks(runner.trace_records())
        return _status_badge(model, sandbox), metrics, traces, logs

    def _chat(
        message: str,
        history: list[dict[str, str]] | None,
        attachments: list[Any] | None,
        model: str,
        sandbox: str,
    ):
        history = list(history or [])
        if not message.strip() and not attachments:
            yield (
                history,
                "",
                None,
                "No file selected.",
                *_refresh_panel(model, sandbox),
            )
            return

        files = _attachment_paths(attachments)
        prompt = _compose_prompt(message, files)
        prompt = f"{prompt}\n\n{_sandbox_context_note(sandbox)}"
        image_urls = _image_data_urls(files)
        started = time.perf_counter()
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": ""})

        streamed_text = ""
        delta_queue: queue.Queue[str | None] = queue.Queue()
        holder: dict[str, Any] = {}
        error_holder: dict[str, BaseException] = {}

        def _worker() -> None:
            def _on_text_delta(delta: str) -> None:
                delta_queue.put(delta)

            runtime = runner.start_run(model, sandbox)
            try:
                holder["result"] = asyncio.run(
                    runtime.run_stream(
                        prompt,
                        session_id=runner.session_id,
                        on_text_delta=_on_text_delta,
                        image_urls=image_urls,
                    )
                )
            except BaseException as exc:  # noqa: BLE001
                error_holder["error"] = exc
            finally:
                runner.finish_run()
                delta_queue.put(None)

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        while True:
            try:
                item = delta_queue.get(timeout=0.1)
            except queue.Empty:
                item = None if not worker.is_alive() else ""
            if item is None:
                break
            if item:
                streamed_text += item
                history[-1]["content"] = streamed_text
                status, metrics, traces, logs = _refresh_panel(model, sandbox)
                yield (
                    history,
                    "",
                    None,
                    "No file selected.",
                    status,
                    metrics,
                    traces,
                    logs,
                )

        worker.join()
        if error_holder:
            raise RuntimeError(str(error_holder["error"]))
        result = holder["result"]
        answer = str(result.output or "")
        history[-1]["content"] = answer
        elapsed = time.perf_counter() - started
        runtime = runner.runtime_for(model, sandbox)
        runtime.telemetry.log(
            "ui_chat_turn",
            model=model,
            sandbox=sandbox,
            elapsed_seconds=round(elapsed, 6),
            attachments=len(files),
            streamed_chars=len(streamed_text),
        )
        status, metrics, traces, logs = _refresh_panel(model, sandbox)
        yield history, "", None, "No file selected.", status, metrics, traces, logs

    with gr.Blocks(
        title="Juno UI",
        fill_height=True,
    ) as app:
        gr.HTML(
            """
            <div id="juno-header">
              <h1><span>✦</span> Juno</h1>
              <p>Your personal AI workspace for research, code, images, and action.</p>
            </div>
            """
        )
        with gr.Row(equal_height=True):
            with gr.Column(scale=7, elem_id="chat-shell"):
                status = gr.Markdown(
                    _status_badge(
                        settings.model
                        if settings.model in _SUPPORTED_MODELS
                        else _SUPPORTED_MODELS[0],
                        settings.sandbox
                        if settings.sandbox in _SUPPORTED_SANDBOXES
                        else "none",
                    ),
                    elem_id="status-badge",
                )
                chat = gr.Chatbot(
                    height=500,
                    show_label=False,
                    elem_id="chatbot",
                    placeholder="Start a conversation with Juno.",
                )
                with gr.Row():
                    message = gr.Textbox(
                        placeholder="Ask Juno anything, or attach an image and ask about it…",
                        lines=2,
                        show_label=False,
                        scale=10,
                        elem_id="composer",
                    )
                    settings_btn = gr.Button(
                        "⚙",
                        min_width=46,
                        elem_id="settings-button",
                    )
                with gr.Row():
                    attachments = gr.File(
                        file_count="multiple",
                        label="Attach files or images",
                        show_label=False,
                        elem_id="attach-zone",
                    )
                    send = gr.Button(
                        "Send ↑",
                        variant="primary",
                        elem_id="send-button",
                    )
                selected_files = gr.Markdown(
                    "No file selected.", elem_id="selected-files"
                )
                with gr.Row(visible=False, elem_id="settings-panel") as picker_row:
                    model_choices = tuple(
                        dict.fromkeys((*_SUPPORTED_MODELS, settings.model))
                    )
                    model = gr.Dropdown(
                        choices=list(model_choices),
                        value=settings.model
                        if settings.model in model_choices
                        else model_choices[0],
                        label="Model",
                    )
                    sandbox = gr.Dropdown(
                        choices=list(_SUPPORTED_SANDBOXES),
                        value=settings.sandbox
                        if settings.sandbox in _SUPPORTED_SANDBOXES
                        else "none",
                        label="Sandbox",
                    )
            with gr.Column(scale=4, min_width=350, elem_id="telemetry-shell"):
                gr.Markdown("### Live Session Telemetry")
                metrics = gr.Markdown("No metrics yet.", elem_id="metrics")
                traces = gr.Textbox(
                    label="Traces",
                    lines=12,
                    max_lines=12,
                    autoscroll=True,
                    interactive=False,
                    elem_id="traces",
                )
                logs = gr.Textbox(
                    label="Logs",
                    lines=7,
                    max_lines=7,
                    autoscroll=True,
                    interactive=False,
                    elem_id="logs",
                )

        picker_open = gr.State(False)
        settings_btn.click(
            _toggle_model_picker,
            inputs=picker_open,
            outputs=[picker_open, picker_row],
        )
        send.click(
            _chat,
            inputs=[message, chat, attachments, model, sandbox],
            outputs=[
                chat,
                message,
                attachments,
                selected_files,
                status,
                metrics,
                traces,
                logs,
            ],
        )
        message.submit(
            _chat,
            inputs=[message, chat, attachments, model, sandbox],
            outputs=[
                chat,
                message,
                attachments,
                selected_files,
                status,
                metrics,
                traces,
                logs,
            ],
        )
        attachments.change(
            _selected_files_text,
            inputs=[attachments],
            outputs=[selected_files],
        )
        gr.Timer(1.0).tick(
            _refresh_panel,
            inputs=[model, sandbox],
            outputs=[status, metrics, traces, logs],
        )

    try:
        app.launch(
            server_name=host,
            server_port=port,
            inbrowser=False,
            theme=gr.themes.Soft(),
            css=_UI_CSS,
            auth=auth,
            show_error=True,
            debug=True,
            max_threads=5,
            share=True,
            prevent_thread_lock=True,
        )
        local_url = getattr(app, "local_url", None)
        share_url = getattr(app, "share_url", None)
        if local_url:
            print(f"Juno UI local URL: {local_url}", flush=True)
        if share_url:
            print(f"Juno UI public URL: {share_url}", flush=True)
        else:
            print("Juno UI public URL: unavailable", flush=True)
        if local_url:
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
    finally:
        runner.close()
