<div align="center">
  <img src="docs/images/juno-banner.png" alt="Juno - Personal AI workspace" width="100%">
</div>

<div align="center">

[![CI](https://github.com/khan2a/juno/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/khan2a/juno/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub issues](https://img.shields.io/github/issues/khan2a/juno)](https://github.com/khan2a/juno/issues)

</div>

# Juno

Juno is a standalone, extensible AI assistant for terminal workflows and a
ChatGPT-style web interface. It supports both cloud model providers and local
inference endpoints such as Ollama and OpenAI-compatible servers. Juno combines
a ReAct agent loop with retrieval, memory, tools, planning, reflection,
sandboxed code, skills, multi-agent workflows, state persistence, evaluation,
and telemetry. Rubric-based evaluation helps Juno maintain consistent reasoning,
improve response quality, and produce clearer, more reliable outputs.

Repository: https://github.com/khan2a/juno

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An API key for the selected model provider
- The `ui` extra for the web interface

## Capabilities

- **Local inference:** run Ollama models or OpenAI-compatible local endpoints
  without sending prompts to a cloud provider.
- **ReAct:** explicit think, tool action, and observation events.
- **Specialization:** auto-focuses behavior for personal assistance, code
  suggestion, and GAIA-style benchmark tasks.
- **RAG:** persistent vector/keyword retrieval with citations.
- **Tools:** generated schemas, parallel calls, timeouts, duplicate validation,
  opt-in caching, approval-ready tool metadata, and built-in visual generation
  for charts/views/shapes (plus public stock chart helper).
- **MCP:** persistent MCP sessions through `MCPToolManager`, plus one-shot tool
  discovery through `load_mcp_tools`.
- **Memory:** JSON session checkpoints, SQLite long-term memory, and recent
  context budgeting.
- **State:** serializable execution checkpoints with plan, reflection, status,
  timestamps, and trace identifiers.
- **Planning:** deterministic plans, step completion, evidence, and reflection.
- **Sandbox:** optional E2B execution or an explicitly trusted local subprocess
  for development. The local sandbox is not an isolation security boundary.
- **Skills:** safe `SKILL.md` discovery and progressive instruction loading.
- **Multi-agent:** sequential, genuinely parallel, loop, router, and delegated
  specialist-agent patterns.
- **Observability:** lifecycle events, logs, token/API/error/latency metrics,
  JSONL traces, and optional OpenTelemetry spans.
- **Evaluation:** 1–5 rubric cards, exact-match, relevance, and LLM-judge support.

## Install

Install Juno and its UI dependencies:

```bash
uv sync --extra ui --extra test
```

Optional integrations can be added as needed:

```bash
uv sync --extra ui --extra mcp --extra search --extra sandbox --extra otel
```

## Configure

Copy `.env.example` to `.env`, then add at least one provider key:

```bash
cp .env.example .env
```

The example supports OpenAI and Anthropic models. You can also export variables
directly in your shell.

Core settings:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `JUNO_MODEL` (default: `gpt-4o-mini`)
- `JUNO_API_BASE` and `JUNO_API_KEY` for a cloud or local OpenAI-compatible provider
- `TAVILY_API_KEY` to enable automatic web search
- `JUNO_DATA_DIR`
- `JUNO_TRACE_PATH`
- `JUNO_SESSION_ROOT`
- `JUNO_LONG_TERM_DB`
- `JUNO_RAG_PATH`
- `JUNO_SKILLS_PATH`
- `JUNO_SANDBOX=none|local|e2b`
- `JUNO_MAX_STEPS`
- `JUNO_TOOL_TIMEOUT`
- `JUNO_CONTEXT_WINDOW`
- `JUNO_USERNAME` and `JUNO_PASSWORD` to enable UI login authentication

Set `JUNO_SANDBOX=local` only for trusted local development.

Never commit `.env` or API keys. `.env` and runtime output directories are
excluded by `.gitignore`.

### Local inference with Ollama

Run [Ollama](https://ollama.com/) locally, pull a model, and configure Juno:

```bash
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
  sudo systemctl stop ollama 2>/dev/null || true

  OLLAMA_HOST=127.0.0.1:11434 \
  OLLAMA_DEBUG=1 \
  OLLAMA_FLASH_ATTENTION=1 \
  OLLAMA_KV_CACHE_TYPE=q8_0 \
  OLLAMA_CONTEXT_LENGTH=4096 \
  ollama serve > ollama-server.log 2>&1 &
  SERVER_PID=$!

  until curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      cat ollama-server.log
      exit 1
    fi
    sleep 0.5
  done
fi

ollama pull gemma4:e2b

export JUNO_MODEL=ollama/gemma4:e2b
export JUNO_API_BASE=http://127.0.0.1:11434
uv run juno chat

if [ -n "${SERVER_PID:-}" ]; then
  kill "$SERVER_PID"
  wait "$SERVER_PID" 2>/dev/null || true
fi
```

Ollama's LiteLLM provider is selected automatically. The `ollama:` and
`ollama_chat/` model prefixes are also supported. Juno can use any
OpenAI-compatible local endpoint by setting `JUNO_API_BASE` and
`JUNO_API_KEY` when the endpoint requires authentication.

## CLI

```bash
uv run juno run "Research and summarize the latest Python changes"
uv run juno run --session project-chat "Continue the previous task"
uv run juno chat
uv run juno ui --host 127.0.0.1 --port 7860
```

To run the UI with Juno logs and telemetry captured, use:

```bash
mkdir -p .juno

export JUNO_LOG_LEVEL=INFO
export JUNO_TRACE_PATH=.juno/juno-traces.jsonl
export PYTHONUNBUFFERED=1

touch juno-ui.log .juno/juno-traces.jsonl
uv run juno ui --host 127.0.0.1 --port 7860 \
  2>&1 | tee juno-ui.log
```

Wait for Gradio to print the startup lines. It may take a few seconds to create
the temporary `*.gradio.live` public URL. If it reports only the local URL,
the public share link could not be created; use `http://127.0.0.1:7860`
instead.

In another terminal, follow Juno's logs and persisted traces:

```bash
tail -n 100 -F juno-ui.log .juno/juno-traces.jsonl
```

The Web UI's right-side panel shows live request, API call, token, error,
latency, trace, and log metrics. The same trace records are persisted to
`.juno/juno-traces.jsonl`, and terminal output is saved to `juno-ui.log`.

Use `uv run juno --help` to see all commands and options.

### Web UI

`juno ui` launches a ChatGPT-style interface with:

- chat dialog and multi-file attachment upload,
- model picker (toggle via ⚙️) for `gpt-5.4-nano` or `claude-haiku-4-5`,
- sandbox picker (toggle via ⚙️) for `none`, `local`, or `e2b`,
- true backend token streaming (via LiteLLM stream responses),
- live right-side panel for session metrics, traces, and logs.

![Juno web interface showing chat and live session telemetry](docs/images/juno-ui.png)

If both `JUNO_USERNAME` and `JUNO_PASSWORD` are set, the UI shows a login page
before users can access Juno.

The UI is also configured to create a temporary public Gradio link at startup.
The public URL is printed in the terminal and should be treated as sensitive:
set both `JUNO_USERNAME` and `JUNO_PASSWORD` before exposing Juno to anyone
outside your trusted local network.

## Python

```python
import asyncio

from juno import create_juno
from juno.rag import Document


async def main():
    juno = create_juno()
    try:
        juno.rag.add_documents(
            Document(
                id="juno-guide",
                text="Juno persists sessions and long-term memory.",
                metadata={"source": "README"},
            )
        )
        result = await juno.run(
            "What does Juno persist?",
            session_id="example",
        )
        print(result.output)
        print(juno.telemetry.snapshot())
    finally:
        juno.close()


asyncio.run(main())
```

Custom tools can be decorated with `juno.tools.base.tool`. MCP tools, specialist
agents, and a replacement model client can be supplied to `create_juno`.

## Project layout

- `src/juno/agent.py`: ReAct runtime and execution lifecycle
- `src/juno/runtime.py`: complete capability composition
- `src/juno/llm.py`: provider-independent LiteLLM client
- `src/juno/rag.py`: retrieval and citations
- `src/juno/memory/`: sessions, long-term memory, and context optimization
- `src/juno/planning.py`: plans and reflection
- `src/juno/sandbox.py`: E2B and explicitly trusted local execution
- `src/juno/skills.py`: skill discovery and progressive loading
- `src/juno/orchestration.py`: multi-agent workflows
- `src/juno/tools/`: tool abstractions, registry, MCP, and web search
- `src/juno/observability.py`: metrics, traces, events, and logs
- `src/juno/evaluation.py`: rubric cards and evaluation runners

## Test

```bash
uv run pytest tests -q
uv run ruff check .
uv run ruff format --check .
```

## Pre-commit hooks

Install the development dependencies and hooks:

```bash
uv sync --extra dev
uv run pre-commit install
```

The hooks run automatically before each commit:

- Standard repository checks catch merge conflicts, invalid JSON/TOML/YAML, private keys, large files, whitespace errors, and debug statements.
- Ruff fixes and checks Python lint errors.
- Ruff verifies Python formatting.
- Bandit scans the source package for common Python security issues.
- Codespell checks source and documentation spelling.
- TruffleHog scans committed changes for verified secrets.
- pytest runs the complete test suite.

Run every hook manually at any time:

```bash
uv run pre-commit run --all-files
```

Made with love using Python and Gradio 🐍❤️✨
