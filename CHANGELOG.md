# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `groq` provider preset: any OpenAI-compatible endpoint can be added with one
  line in `OPENAI_COMPATIBLE_PROVIDERS` (base URL + accepted key variables);
  `KNOWN_PROVIDERS`, default URLs, key resolution and CLI choices derive from it.
- `.pre-commit-config.yaml` (ruff + hygiene hooks) and `pre-commit` in the `dev`
  extra, so local commits run the same checks as CI.

## [0.1.0] - 2026-12-20

### Added

- Agent loop with a hard `max_steps` budget, per-step usage accounting and
  `strict` mode that raises `MaxStepsExceeded`.
- `ToolRegistry` with JSON-schema inference from type hints and docstrings,
  argument validation, best-effort coercion of string values, unknown-argument
  notes, result truncation, and error results instead of exceptions.
- Providers: Ollama (`/api/chat`), OpenAI-compatible (`/chat/completions`), and
  offline `EchoProvider` / `ScriptedProvider` for tests and demos.
- `HttpJsonClient` with bounded retries (transport errors, 408/409/425/429/5xx),
  exponential backoff, and explicit `ProviderError` mapping.
- Configuration with file (`TOML`/`JSON`), environment (`AGENTFORGE_*`) and
  override precedence; unknown keys are rejected.
- Built-in tools: `calculator` (AST whitelist), `current_time`,
  `read_text_file` and `list_directory`, the last two confined to a workspace
  root against traversal and symlink escapes.
- `Conversation` memory with bounded trimming that preserves protocol integrity
  (no orphaned tool messages) and JSON persistence.
- `JsonlTracer` with credential redaction; `NullTracer` by default.
- CLI: `run`, `chat`, `tools`, `doctor`, `init`, `--version`, `--json`, `--trace`.
- Python 3.11+ (stdlib `tomllib` for TOML configuration; no extra dependency).
- 178 offline `unittest` tests, Ruff lint configuration, GitHub Actions CI across
  Python 3.10–3.13.
- Documentation: README (EN/RU), architecture, provider guide, tool guide, ADR 0001,
  security policy, contributing guide.

[Unreleased]: https://github.com/Goplej/AgentForge-X/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Goplej/AgentForge-X/releases/tag/v0.1.0
