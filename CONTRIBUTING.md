# Contributing to AgentForge-X

Thanks for taking a look. This project values small, well-tested changes over
large ones, and it stays dependency-free on purpose.

## Setup

```bash
git clone https://github.com/Goplej/AgentForge-X.git
cd AgentForge-X
python -m pip install -e ".[dev]"
pre-commit install          # runs ruff + hygiene hooks on every commit
python -m unittest discover -s tests -v
ruff check . && ruff format --check .
```

No model or API key is needed: the suite uses the offline providers. pytest also
works if you prefer it (`python -m pytest`), but `unittest` is the baseline so the
suite runs on a bare interpreter.

## Ground rules

1. **No new runtime dependencies** without an ADR in `docs/adr/`. `pyproject.toml`
   must keep `dependencies = []`.
2. **Every behaviour change needs a test.** Tests live in `tests/`, use
   `unittest`, and must run offline and deterministically.
3. **Public API changes need a changelog entry** under `## [Unreleased]` in
   `CHANGELOG.md`.
4. **Keep the loop readable.** `agent.py` should remain something a newcomer can
   read top to bottom in a few minutes.
5. **Do not weaken the sandbox.** If a change makes `read_text_file` accept a path
   outside the workspace root, or `calculator` evaluate a name, it will be
   rejected regardless of the motivation.

## Style

- `ruff check .` must pass (config in `pyproject.toml`, line length 100).
- Type hints on all public functions; `from __future__ import annotations` at
  the top of modules.
- Docstrings on modules, public classes and tools. For tools the first paragraph
  becomes the description the model sees, so write it for a model, not just for
  a human.
- Prefer explicit error types from `agentforge_x.errors` over bare `Exception`.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/):

```
feat(providers): add Groq provider
fix(registry): coerce string floats for float parameters
test(tools): cover symlink escape in read_text_file
docs: explain retry policy
```

Scope is the module touched (`agent`, `registry`, `config`, `providers`,
`tools`, `cli`, `memory`, `tracing`, `docs`, `ci`).

## Pull requests

- Keep the diff focused; one concern per PR.
- Fill in the PR template: what changed, why, how it was tested.
- CI must be green (lint + tests on Python 3.11–3.13).
- Draft PRs are welcome for early feedback.

## Adding a provider or tool

- Provider: follow [docs/providers.md](docs/providers.md), add it to
  `KNOWN_PROVIDERS` and `build_provider`, test the wire format with a stub client.
- Tool: follow [docs/writing-tools.md](docs/writing-tools.md), and include a test
  for both the happy path and at least one bad input.

## Reporting bugs

Use the issue template and include: version (`agentforge-x --version`), Python
version, provider and model, the output of `agentforge-x doctor` (it redacts your
API key), and a minimal reproduction. Never include real credentials.

Security issues go through [SECURITY.md](SECURITY.md), not the public tracker.
