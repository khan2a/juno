# Juno

Juno is a standalone personal AI assistant built from scratch. It combines a
ReAct loop with retrieval, memory, tools, planning, reflection, sandboxed code,
skills, multi-agent workflows, state persistence, evaluation, and telemetry.

## Capabilities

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

Run directly from the `juno` directory:

```bash
cd juno
uv sync
uv run juno --help
```

Or install it:

```bash
uv pip install .
```

Optional integrations:

```bash
uv sync --extra mcp --extra search --extra sandbox --extra otel
uv sync --extra ui
```

## Configure

Copy `.env.example` and export a model key:

```bash
export OPENAI_API_KEY=...
export JUNO_MODEL=gpt-4o-mini
```

Supported generic settings include:

- `JUNO_API_BASE`
- `JUNO_API_KEY`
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

## CLI

```bash
uv run juno run "Research and summarize the latest Python changes"
uv run juno run --session project-chat "Continue the previous task"
uv run juno chat
uv run juno ui --host 127.0.0.1 --port 7860
```

### Web UI

`juno ui` launches a ChatGPT-style interface with:

- chat dialog and multi-file attachment upload,
- model picker (toggle via ⚙️) for `gpt-5.4-nano` or `claude-haiku-4-5`,
- sandbox picker (toggle via ⚙️) for `none`, `local`, or `e2b`,
- true backend token streaming (via LiteLLM stream responses),
- live right-side panel for session metrics, traces, and logs.

If both `JUNO_USERNAME` and `JUNO_PASSWORD` are set, the UI shows a login page
before users can access Juno.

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

- `agent.py`: ReAct runtime and execution lifecycle
- `runtime.py`: complete capability composition
- `llm.py`: provider-independent LiteLLM client
- `rag.py`: retrieval and citations
- `memory/`: sessions, long-term memory, and context optimization
- `planning.py`: plans and reflection
- `sandbox.py`: E2B and explicitly trusted local execution
- `skills.py`: skill discovery and progressive loading
- `orchestration.py`: multi-agent workflows
- `tools/`: tool abstractions, registry, MCP, and web search
- `observability.py`: metrics, traces, events, and logs
- `evaluation.py`: rubric cards and evaluation runners

## Test

```bash
uv run pytest tests -q
uv run ruff check .
uv run ruff format --check .
```
