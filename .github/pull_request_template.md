## What changed

<!-- One or two sentences. Link the issue if there is one: Closes #123 -->

## Why

<!-- The problem this solves. If it is a bug: what went wrong, and how a user would hit it. -->

## How it was tested

- [ ] `python -m unittest discover -s tests -v` passes
- [ ] `ruff check .` passes
- [ ] New/changed behaviour has a test
- [ ] Ran a real agent against a model (which one?):

## Checklist

- [ ] No new runtime dependencies (`dependencies = []` in `pyproject.toml`)
- [ ] Public API change documented in `CHANGELOG.md` under `## [Unreleased]`
- [ ] No secrets, keys or private data in the diff, tests or traces
- [ ] Sandboxing behaviour unchanged or strengthened (`read_text_file`, `calculator`)
