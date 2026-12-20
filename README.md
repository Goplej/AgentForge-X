# AgentForge-X

[![CI](https://github.com/Goplej/AgentForge-X/actions/workflows/ci.yml/badge.svg)](https://github.com/Goplej/AgentForge-X/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/runtime%20deps-0-brightgreen.svg)](pyproject.toml)

A small, **zero-dependency** Python framework for building, running and testing
tool-using AI agents. Local-first: it works with Ollama out of the box, and with
any OpenAI-compatible endpoint when you need one.

- **Zero runtime dependencies** — the core is stdlib only (`urllib`, `json`, `ast`).
  Nothing to audit, nothing to pin, nothing to break.
- **Model-agnostic** — Ollama and OpenAI-compatible providers ship in the box;
  a provider is ~80 lines (see [docs/providers.md](docs/providers.md)).
- **Safe by default** — tools are validated against their type hints, every tool
  failure is returned to the model instead of crashing the run, and the built-in
  file tools are confined to a workspace root (traversal and symlink escapes are
  rejected).
- **Testable offline** — `ScriptedProvider` replays exact conversations, so the
  whole agent loop is unit-tested with no network, no model download, no cost.
- **Observable** — every run can be written as JSON Lines, with credential-like
  keys redacted before they hit disk.

## Quickstart (60 seconds)

```bash
git clone https://github.com/Goplej/AgentForge-X.git
cd AgentForge-X
python -m pip install -e .          # no dependencies to download

ollama pull llama3.1                # or any model you like
agentforge-x doctor                 # verifies config + provider connectivity
agentforge-x run "What is (2 + 3) * 4 ** 2? Use the calculator tool."
```

No model installed? Everything works offline with the deterministic echo provider:

```bash
agentforge-x run "hello" --provider fake
```

## Use it as a library

```python
from agentforge_x import Agent, OllamaProvider, ToolRegistry

registry = ToolRegistry()


@registry.tool()
def word_count(text: str) -> dict:
    "Count words and characters in a string."
    return {"words": len(text.split()), "characters": len(text)}


agent = Agent(provider=OllamaProvider(model="llama3.1"), tools=registry)
result = agent.run("How many words are in: the quick brown fox?")

print(result.answer)
print([r.content for r in result.tool_results])  # what the tools actually returned
```

The tool's JSON schema sent to the model is derived from the type hints and the
docstring — no decorator arguments to keep in sync.

## Built-in tools

| Tool | Purpose |
| --- | --- |
| `calculator` | Arithmetic via an AST whitelist — code execution is impossible, not merely unlikely. |
| `current_time` | Current time in ISO 8601, optionally offset from UTC. |
| `list_directory` | List a directory inside the workspace root. |
| `read_text_file` | Read a text file inside the workspace root (byte-capped, truncation marked). |

`agentforge-x tools` prints the exact schemas the model sees.

## CLI

| Command | What it does |
| --- | --- |
| `agentforge-x run "prompt"` | One prompt, one answer. `--json` for machine-readable output. |
| `agentforge-x chat` | Interactive multi-turn session; history is kept in memory. |
| `agentforge-x tools` | List built-in tools and their signatures. |
| `agentforge-x doctor` | Show resolved config and check provider connectivity (exit 1 on failure). |
| `agentforge-x init` | Scaffold `.agentforge.toml` + `.env.example` into the current directory. |

Common flags: `--provider`, `--model`, `--base-url`, `--max-steps`,
`--temperature`, `--trace traces/run.jsonl`, `--workspace <dir>`.

## Configuration

Precedence, highest first: **CLI flags → environment → config file → defaults**.
Unknown keys are an error, so a typo fails loudly instead of being ignored.

```toml
# .agentforge.toml  (created by `agentforge-x init`)
provider = "ollama"        # ollama | openai | fake
model = "llama3.1"
# base_url = "http://localhost:11434"
temperature = 0.2
max_tokens = 1024
max_steps = 8
timeout_s = 60.0
workspace_root = "."
# trace_path = "traces/run.jsonl"
```

Every key has an `AGENTFORGE_*` environment variable, e.g. `AGENTFORGE_MODEL`,
`AGENTFORGE_API_KEY`. OpenAI-compatible providers also accept their conventional
variables (`OPENAI_API_KEY`, `GROQ_API_KEY`). Secrets belong in `.env`, which is
git-ignored.

## Providers

| Provider | Use case | Notes |
| --- | --- | --- |
| `ollama` | Local models, default | No API key; tool calling needs a model that supports it (`llama3.1`, `qwen2.5`, ...). |
| `openai` | OpenAI and anything compatible (vLLM, LM Studio, OpenRouter) | Set `base_url` for non-OpenAI endpoints. |
| `groq` | Groq (OpenAI-compatible, very fast) | Preset: `base_url` and `GROQ_API_KEY` are handled for you. |
| `fake` | Demos, tests, CI | Deterministic echo; never touches the network. |

## Reliability semantics

Worth knowing, because they define how a run can end:

- `max_steps` bounds the number of model turns. When the budget runs out,
  `RunResult.stop_reason == "max_steps"` (or `MaxStepsExceeded` with `strict=True`).
- A failing tool produces `ToolResult.is_error == True` and its message goes back
  to the model so it can correct itself. Only provider failures raise.
- HTTP retries cover transport errors plus 408/409/425/429/5xx, with exponential
  backoff. Other 4xx fail immediately — retrying a bad request only burns quota.
- Tool output is capped (8 000 chars by default, `ToolRegistry.max_result_chars`)
  so one noisy tool cannot flood the context window.

## Tracing

```python
from agentforge_x import Agent, JsonlTracer, OllamaProvider

agent = Agent(provider=OllamaProvider("llama3.1"), tracer=JsonlTracer("traces/run.jsonl"))
```

Each line is a JSON event (`run_start`, `assistant`, `tool_call`, `tool_result`,
`run_end`) tagged with a `run_id`, so `jq` or a spreadsheet can reconstruct the
run. Keys matching `api_key`, `authorization`, `token`, `password`, `secret`, ...
are replaced with `***redacted***` before writing.

## Development

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v   # 178 tests, ~4 s, fully offline
ruff check .
```

The suite uses only `unittest`, so it runs with or without `pytest` installed.
No test needs a network, a model, or an API key — CI would fail loudly otherwise.

## Project layout

```
src/agentforge_x/
  agent.py            # the loop: model -> tools -> model -> answer
  registry.py         # tool schema inference, validation, safe execution
  config.py           # settings resolution + provider wiring
  memory.py           # conversation history, trimming, JSON persistence
  tracing.py          # JSONL traces with redaction
  tools/builtin.py    # calculator, time, sandboxed file access
  providers/          # ollama, openai-compatible, offline fakes
docs/                 # architecture, provider and tool guides, ADRs
examples/             # runnable examples, including an offline one
tests/                # offline unit and CLI tests
```

Design rationale lives in [docs/architecture.md](docs/architecture.md) and
[docs/adr/](docs/adr/).

## Status and roadmap

Pre-alpha (`0.1.0`). The public API is small on purpose and may still change.
Next up: streaming responses, `asyncio` support, MCP tool import, and a
conversation store with a pluggable backend. Ideas and bug reports are welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).

---

[Русская версия](README.ru.md)
