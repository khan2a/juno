# Juno Code Review

Scope: `juno/` package (agent loop, LLM layer, tools/MCP, memory, RAG, planning,
sandbox, orchestration, observability, evaluation, UI, CLI) checked against the
12-point brief and `scratch_agents/` conventions.

Tags: **(reproduced)** = confirmed by running the code; **(reading)** = from
source inspection, not executed. Existing suite: `38 passed`. `ruff check` is clean.

---

## Blockers

### B1. Context trimming can orphan tool results (reproduced)
- `memory/context_optimizer.py:44-52` drops events from the front by character
  size, with no regard for turn structure. `agent.py:323-325` applies it on every step.
- Reproduced: with a budget that keeps the `observe` event but drops its `think`
  (tool-call) event, `build_messages` (`llm.py:76-83`) emits `['tool', 'assistant']`.
  OpenAI-compatible APIs reject a `tool` message that does not follow an assistant
  `tool_calls` message, so any long session fails with HTTP 400 once it exceeds the budget.
- Fix: trim by turn groups (think+observe kept or dropped together), always keep
  the first user message and the active plan, and validate the message list before send.
  Add a regression test with a tool-call pair straddling the cut.

### B2. `SequentialWorkflow` crashes with a real `Agent` (reproduced)
- `orchestration.py:48-58`: `_invoke_agent` inspects the second parameter name of
  `run()`. `Agent.run` has `context` as its second parameter, so it passes the branch
  `state` dict as `context`. `agent.py:122-123` then fails with
  `AttributeError: 'dict' object has no attribute 'final_result'`.
- The orchestration tests only use stub agents with `run(self, input)`
  (`tests/test_advanced_capabilities.py:79-95`), so this is not covered.
- Fix: don't infer intent from parameter names. Use an explicit adapter, or pass an
  `ExecutionContext` to agents that accept one. Add a test that runs two real
  `Agent` instances with a fake model.

### B3. Rubric scoring without an LLM judge is meaningless (reproduced)
- `evaluation.py:141-149`. `combined` already includes `criterion.description`, so
  `criterion.description.lower() in combined` is always true and every criterion
  scores 5. Reproduced: an unrelated output (`"banana smoothie recipe"`) scores
  `accuracy: 5`.
- The reference branch (`:144-147`) measures overlap between the reference and
  output+criterion-description words, then feeds an unordered `set` join back into
  `relevance_score`. Its result depends on criterion wording, not on answer quality.
- LLM-judge path (`:128-137`, reading): an async judge called inside a running loop
  raises `RuntimeError`, which triggers a second call with a different signature, leaving
  an un-awaited coroutine. `:138` takes the first digit 1–5 of the reply, so `"10"` becomes 1.
- Fix: remove the heuristic fallback (return "unscored" or raise). Make the judge async-first
  and parse scores as strict JSON. Add a test asserting an unrelated output scores low.

### B4. `recall` returns stale results after `remember` (reproduced)
- `runtime.py:246-256` sets `cache_ttl_seconds=10` on `recall`, but nothing invalidates
  the cache on writes. Reproduced with `ToolRegistry`: `recall` → `[]`, then `remember`,
  then `recall` → still `[]`. A fact saved in the last 10 seconds is invisible.
- Fix: invalidate on write (for example `ToolPolicy(invalidates=("recall",))`), key the
  cache on a memory version counter, or drop caching for `recall`.

### B5. `delegate` leaks `_sub_agent` into the model-facing schema (reproduced)
- `runtime.py:213-218`: `_sub_agent: Agent = sub_agent` is a default parameter. It shows
  up in the tool schema (reproduced: properties `['task', '_sub_agent']`). Because kwargs
  override closure defaults, the model can pass `_sub_agent` as a string and replace the specialist.
- Fix: build the closure with a factory (`make_delegate(agent)` returning
  `async def delegate(task: str)`), and make `function_to_input_schema` skip
  underscore-prefixed parameters.

### B6. E2B sandbox can run user code twice (reading)
- `sandbox.py:117-128`: `except TypeError:` calls `client.run_code(code)` a second time.
  Any `TypeError` raised after the first call has already executed the code (including
  inside the SDK) runs it again, duplicating side effects. Line 124 (`getecution`) is
  an obscure walrus construction that should be a plain variable.
- Fix: check the SDK signature with `inspect.signature` before calling, and never
  re-execute on error. Surface the exception.

### B7. Code execution has no approval gate and is reachable from the browser (reading)
- `tools/base.py:36,47`: `requires_confirmation` and `get_confirmation_message` exist
  but nothing consumes them (`grep` finds no use outside `base.py`). The brief asks for
  approval-ready tools; nothing enforces it.
- `runtime.py:204-209` registers `execute_python` for every sandbox, including `local`.
  That runs host Python with the user's privileges, with no CPU, memory, filesystem or
  network limits (`sandbox.py:178-185`).
- `ui.py:21,302-308` lets any browser client switch the sandbox to `local`. The UI has no
  authentication, and `--host` is configurable (`cli.py:95`). Web-search or MCP output can
  carry prompt injection that drives `execute_python`.
- Fix: enforce confirmation in `ToolRegistry.execute` before the call. Remove `local` from
  the UI dropdown (or gate it behind an env flag and loopback-only binding). Refuse
  non-loopback binds without auth. Add resource limits to `LocalSubprocessSandbox`.

---

## Improvements

### Correctness
- **I1. Duplicated run loops.** `agent.py:70-132` and `134-196` are near-identical and
  already diverge: `run` adds the user event only when `user_input` is truthy, `run_stream`
  always does. Extract one `_run_loop`.
- **I2. Truthiness on `final_result`.** `agent.py:106,170` loop `while not context.final_result`.
  An empty-string answer keeps looping until `max_steps`, but `agent.py:114` checks
  `is not None`. Use a sentinel and one check.
- **I3. Session checkpoints store events twice.** `agent.py:550-557` writes events in
  `Session.events` and again in `metadata.context.events`. A reproduced session file held
  the same base64 image twice (`data:image` appears twice). Store once and keep attachments
  out of session JSON (use file references).
- **I4. Retrieved knowledge is trusted and unbounded.** `agent.py:362-367` injects top-k
  full documents into the system prompt with no token cap and no untrusted-data framing.
  Cap per-document size and wrap retrieved text and tool output as quoted data.
- **I5. Blocking retrieval in async code.** `agent.py:494-499` calls the retriever
  synchronously. `rag.py:208-209` with `LiteLLMEmbeddingProvider` (`rag.py:52`, synchronous
  `litellm.embedding`) blocks the event loop on every turn. Use `asyncio.to_thread` or an async embedder.
- **I6. Configured API key is never passed.** `runtime.py:258-262` builds `LlmClient` with
  only `api_base`. `JUNO_API_KEY` is parsed (`config.py:50`) and documented in the README but
  is never used. The key check (`config.py:69`) can pass while LiteLLM has no credentials.
- **I7. Streaming token counts are always zero.** `llm.py:179-188` reads `chunk.usage`, but
  nothing requests `stream_options={"include_usage": True}` (none in the repo). The UI runs
  streaming (`ui.py:216`), so the token metric is probably zero there (reading; verify against your provider).
- **I8. Silent error swallowing and no retries.** `llm.py:136-141` and `:255-260` convert every
  exception into `error_message`, so `_parse_response` JSON errors (`llm.py:327`) look like opaque
  provider failures. There is no `timeout`, no `num_retries` for 429/5xx, and the streaming path
  maps malformed tool-call JSON to `{}` (`llm.py:233-235`) while the non-streaming path raises.
  Make the two paths consistent and add timeouts and retries.
- **I9. Token estimate uses `repr`.** `context_optimizer.py:24` uses `str(event)`, the Pydantic
  repr with ids, timestamps and field names. It overestimates and does not match the payload.
  Estimate from serialized content, or use LiteLLM's token counter.
- **I10. Dead summarization path.** The optimizer's `summarize` hook is never passed
  (`agent.py:323-325`, `runtime.py:280-281`), so dropped history is silently lost. `agent.py:327-331`
  handles dict events that nothing produces. Either wire summarization (needed for "efficient
  context management") or remove the branch.
- **I11. No pinned context.** The oldest events, including the original task and the active plan,
  are the first to go (`context_optimizer.py:44-52`). Pin the first user message and plan state.
- **I12. Cache and timeout edge cases.** `registry.py:246-248`: waiters on an in-flight task bypass
  the timeout. If the first caller's `wait_for` cancels the shared task, waiters get
  `CancelledError`, which is a `BaseException` and is not caught by `agent.py:283`. The cache
  (`registry.py:212,262-265`) never evicts. Use a bounded LRU, shield the shared task, and convert
  cancellation for waiters.
- **I13. No argument validation.** `registry.py:250` calls `tool(context, **arguments)` with
  model-generated arguments that are never checked against the JSON schema. MCP schemas pass
  through verbatim (`tools/mcp.py:45,118`). Validate before execution and return a structured
  error the model can correct.
- **I14. Silent MCP content loss.** `tools/mcp.py:11-17` keeps only text blocks and drops images
  and resources without any signal.

### Efficiency
- **E1. One MCP process per call.** `tools/mcp.py:23-34` (`_create_mcp_tool`) starts a new stdio
  server for every invocation. `MCPToolManager` (`:68-121`) keeps one alive but is not used by
  default. The two `call_mcp` implementations (`:20-48` and `:98-121`) are duplicated.
- **E2. Leaked MCP process on partial startup.** `mcp.py:79-86`: if `initialize()` or
  `list_tools()` fails, the stdio context is never exited. Use `contextlib.AsyncExitStack`.
- **E3. RAG rewrites and rescans everything.** `rag.py:108,169-182` rewrites the whole JSON file
  on every `add`. `rag.py:110-127` re-tokenizes every document per query. There is no chunking,
  no IDF or BM25 weighting, and no index. Use SQLite FTS5 (already used by `long_term.py`) or a
  vector index, and batch writes.
- **E4. Session writes grow with history.** `agent.py:545-558` and `session.py:90-105` rewrite the
  full checkpoint each run. Consider an append-only event log.
- **E5. Telemetry grows without bound.** `observability.py:48,65` keeps every record in memory.
  `observability.py:68-69` opens the trace file for each record. `ui.py:101-103,241` copies the
  full record list every second and on every streamed token (`observability.py:167-169`). Use a
  bounded deque, a buffered writer, and tail-only snapshots.
- **E6. Per-call client and lossy errors in search.** `tools/search.py:23` builds a new
  `TavilyClient` per call. `search.py:155-156` returns errors as success strings. Return structured errors.

### Requirement gaps against the brief
- **Req 1, ReAct.** The think event is raw LLM output with no step id, no action-observation
  linkage, and no reasoning field. Add a step id to events and capture provider reasoning when available.
- **Req 2, RAG.** No embedding provider is wired (`runtime.py:173`), so retrieval is keyword-only.
  There is no chunker or document loader, and `citations()` (`rag.py:214-222`) is never used,
  so answers cannot cite sources. Wire `LiteLLMEmbeddingProvider`, add hybrid search and a
  chunker, and return citations.
- **Req 3, custom tools.** Enforce `requires_confirmation` (B7) and validate arguments (I13).
  Skill `allowed_tools` is parsed (`skills.py:158-176`) but never enforced. Enforce or drop it.
- **Req 4, MCP.** See E1 and E2 above.
- **Req 5, memory.** Long-term memory is tool-only (`runtime.py:192-200`). Nothing recalls it
  automatically into the prompt. `LongTermMemory.save(id="x")` stores text `"x"` under a random uuid
  (`long_term.py:62-68`). Search has no ranking (no `ORDER BY` or bm25), and the `LIKE` fallback does
  not escape `%` or `_` (`long_term.py:112`). The shared SQLite connection has no lock
  (`long_term.py:26`), and the UI calls it from several threads. `JsonFileSessionStore` has no
  cross-process lock, so concurrent UI and CLI runs on one session are last-writer-wins
  (`session.py:90-105`). `load` raises on corrupt JSON (`session.py:107-112`) while `list` skips it.
- **Req 6, state.** `ExecutionContext.trace_id` (`context.py:32`) is never set. Sub-agents do not
  inherit session, trace or budget (`runtime.py:217`), so there is no parent-child link and no
  bound on delegation depth or cost.
- **Req 7, planning and reflection.** The planner is passive: the LLM must call `create_plan`, and
  nothing forces a reflect step. `mark_failed` is not exposed as a tool (`planning.py:141-148`).
  `get_next_step` silently skips steps whose dependency failed. `complete_step` and `reflect`
  duplicate the plan rehydration (`runtime.py:109-150`). Add a plan-execute-reflect loop with a step budget.
- **Req 8, sandbox.** See B6 and B7. The E2B client is cached per instance, so state persists across
  runs (`sandbox.py:64-83`). Document this or reset per run. Neither sandbox caps output size
  (`sandbox.py:211-215`, `:91-116`).
- **Req 9, skills.** Skills are discovered and loaded safely (`skills.py:102-135`), but `allowed_tools`
  is unused (see Req 3). `sandbox_executable` and `get_source_code` (`tools/base.py:77-144`) are dead code.
- **Req 10, orchestration.** See B2. `delegate` runs the sub-agent without budget or context.
  `_await_result` (`orchestration.py:16-25`) calls `asyncio.run`, which fails inside a running loop, and
  re-imports `asyncio` inside the function. `ParallelWorkflow` has no concurrency limit.
- **Req 11, observability.**
  - `Telemetry.span` (`observability.py:112`) is never called by the agent, so there are no run, LLM or
    tool spans and no parent-child hierarchy. The README's "optional OpenTelemetry spans" overstates
    what runs.
  - Tool arguments and results are not logged (`observability.py:237-254`), and there is no run input
    or output log. Add these with a redaction policy.
  - Missing metrics: context-window utilization (the budget is set in `runtime.py:281` but never measured),
    cost (`llm.py:343` collects it and nothing records it), p50/p95 latency, error rate (errors divided
    by requests is never computed), and retry count.
  - LLM error responses are raised (`agent.py:251-252`) and counted only as run errors.
  - No service start or stop logs (`create_juno`, `close`, CLI, UI).
  - `Event.timestamp` uses naive `datetime.now()` (`models.py:140`) while `context.py` uses UTC.
  - `MetricsSnapshot` repeats `task_latency` and `task_latency_seconds` (`observability.py:28-30,107-108`).
- **Req 12, rubric evaluation.** See B3. There is no agent-level harness: nothing runs the agent over a
  dataset and scores outputs plus trajectories (tool calls, steps, tokens, latency). `run_evaluation`
  accepts only strings (`evaluation.py:202-214`). Add a dataset runner, pass rates, and judge calibration.

### UI
- **U1.** `runtime_for` closes a runtime a worker thread may still use (`ui.py:140-152`), both when the
  model or sandbox dropdown changes mid-turn and from the 1-second timer (`ui.py:343-347`). Guard it with a lock.
- **U2.** One global `session_id` is shared by all browser clients (`ui.py:138`), so every tab shares history.
- **U3.** `asyncio.run` runs per turn in a new thread (`ui.py:216`) against a shared LiteLLM client. Verify
  there are no "event loop closed" errors on the second turn.
- **U4.** Switching model or sandbox recreates the runtime (`ui.py:148-149`), which resets metrics and traces.
- **U5.** The model list is hard-coded (`ui.py:20`) and ignores the configured model.

### Config, packaging and tests
- **D1.** `juno/` is untracked in git (`git status` shows `?? ./`). Runtime artifacts (`juno/.juno/`,
  `juno/.juno-test/`, `.pytest_cache`, `.ruff_cache`) are not ignored. Add `juno/.gitignore` before committing.
- **D2.** `ruff format --check .` fails for `agent.py`, `llm.py`, `ui.py` and `tests/test_agent_core.py`,
  and the README lists that command under Test.
- **D3.** `tools/tavily_mcp.py:1-15` calls `load_dotenv()` and builds `TavilyClient` at import time with a
  possibly-`None` key. It duplicates `tools/search.py`. Make the client lazy.
- **D4.** Missing regression tests for B1–B6, plus the context-trimming tool-call pair, real-`Agent`
  workflows, `recall` cache invalidation, the `delegate` schema, E2B single execution, and the UI
  runtime-switch race.

---

## Suggestions

- **S1.** `specialization.py:22-23` hard-codes a benchmark question ("eliud kipchoge", "perigee") in the
  GAIA detector. Remove it. `specialization.py:10-15` matches common words such as `fix` and `pr`, so
  "fix my schedule" becomes code mode. Use a scored classifier or an explicit mode argument.
- **S2.** Unify memory behind one protocol so `LongTermMemory` and `RAG` share embedding and retrieval.
- **S3.** `planning.py` uses dataclasses with `asdict`, so `PlanStep.result: object` can hold non-JSON
  values and break `json.dump` in the session store. Use Pydantic models or restrict `result` to JSON types.
- **S4.** Add `step` and `parent_id` to `Event` so traces can be reconstructed without timestamp ordering.
- **S5.** `llm.py:277-281`: `ask()` puts the prompt in a system message and sends `"Please respond."` as
  the user turn. Put the prompt in the user message. Structured output (`llm.py:302`) has no repair retry;
  one retry with the validation error would help.
- **S6.** `llm.py:45-85` and `context_optimizer.py:16-24` both special-case dicts and events. Use one
  typed event path.
- **S7.** `tools/base.py:124-144` parses decorator text line by line. Drop it with the dead sandbox code
  (Req 9), or use `ast`.
- **S8.** `cli.py:46,116` check the model key twice (once in `main`, once in `run_prompt`). `cli.py:64`
  calls blocking `input()` inside an async function. `juno chat` could use `run_stream`.
- **S9.** `orchestration.py:22` re-imports `asyncio` locally, and `:35-36` (`_agent_output`) pairs `getattr`
  with `hasattr` for the same check. Clean both up.
