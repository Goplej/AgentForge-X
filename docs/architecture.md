# Architecture

AgentForge-X is intentionally small: six modules make up the runtime, and each
one has a single job. This document explains how they fit together and why the
boundaries sit where they do.

## Module map

| Module | Responsibility | Must not do |
| --- | --- | --- |
| `agent.py` | Drive the model/tool loop, enforce `max_steps`, emit events | Know about HTTP or JSON schemas |
| `registry.py` | Derive tool schemas, validate/coerce arguments, run tools | Call a model |
| `config.py` | Resolve settings, validate them, build the provider | Read tool results |
| `providers/` | Translate messages to/from a wire format | Contain agent policy |
| `memory.py` | Hold history, trim it, persist it | Mutate messages |
| `tracing.py` | Record events as JSONL, redact secrets | Change run behaviour |

## The loop

```
run(prompt)
  conversation += user message                       # memory.py
  for step in 1..max_steps:
      completion = provider.complete(conversation, tools)   # providers/
      conversation += assistant message
      if no tool calls:  stop_reason = "final";  break
      for call in tool_calls:
          result = registry.call(call)               # registry.py
          conversation += tool message(result)
  stop_reason = "final" | "max_steps"
```

Every iteration sends the *whole* transcript, because chat APIs are stateless.
That is also why tool output is capped (`max_result_chars`) and why the
conversation can be bounded (`Conversation(max_messages=...)`).

## Design decisions

**Zero runtime dependencies.** `urllib.request` is enough for JSON-over-HTTP,
and every dependency you add is a supply-chain surface plus a pin you have to
maintain. The entire core is importable on a bare Python 3.11 install.

**Tool failure is data, not an exception.** A model that asks for a file that
does not exist should be told so and get another turn. `ToolRegistry.call`
therefore always returns a `ToolResult`; only provider/transport failures raise.
This is why the agent loop has no `try/except` around tool execution — the
registry already guarantees it cannot raise.

**`max_steps` is a hard budget.** Without it, a confused model can loop forever
and spend real money. The default is 8; `strict=True` turns exhaustion into an
exception for scripts that must not silently return partial work.

**Schemas come from type hints.** Keeping a decorator schema in sync with the
function signature is a bug generator. `infer_parameters` reads the signature
and hints; `Literal` becomes `enum`, `Optional` becomes nullable, defaults make
parameters optional. Explicit `parameters=` remains available as an escape hatch.

**Providers are ~80 lines.** They translate, they do not reason. Retry policy
lives in `HttpJsonClient` so it is identical across providers and testable once.

**Sandbox roots are closures.** `make_builtin_registry(root)` binds the root;
there is no module-level global, so two agents in one process cannot leak access
to each other's workspace.

## Failure semantics

| Failure | Behaviour |
| --- | --- |
| Tool raises | `ToolResult(is_error=True)` with the message; loop continues |
| Model calls unknown tool | Same as above, message lists available tools |
| Provider 5xx / network | Retried (`retries=2`, exponential backoff), then `ProviderError` |
| Provider 4xx (except 408/409/425/429) | `ProviderError` immediately |
| Provider returns malformed JSON / call | `ProviderError` with the offending body snippet |
| `max_steps` reached | `stop_reason="max_steps"`, or `MaxStepsExceeded` in strict mode |
| Invalid config | `ConfigError` before any network call |

## Threading and concurrency

The runtime is synchronous and single-threaded per agent. A `Conversation` and
an `Agent` are not safe to share across threads; create one per worker. The only
shared-state concern that mattered — the sandbox root — is closure-bound, and
`JsonlTracer` guards its file handle with a lock so concurrent runs can append to
one trace file safely.

## Extension points

- **New provider** — implement `complete()` and `health_check()`; see
  [providers.md](providers.md).
- **New tool** — decorate a function; see [writing-tools.md](writing-tools.md).
- **Custom observer** — pass `on_event=` to `Agent`, or implement the `Tracer`
  protocol for a different sink (OpenTelemetry, SQLite, ...).
- **Custom memory** — subclasses of `Conversation` that override `_trim()` can
  implement summarisation instead of truncation.

## What is deliberately missing

Streaming, `asyncio`, multi-agent orchestration, and a vector store. Each would
add dependencies or API surface that the current scope does not need yet; the
roadmap in the README tracks them as decisions, not accidents.
