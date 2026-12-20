# ADR 0001 — Initial architecture of AgentForge-X

- **Status:** Accepted
- **Date:** 2026-12-20
- **Deciders:** project owner
- **Context:** the repository was an empty scaffold; the shape of the framework
  had to be chosen before any code existed.

## Context

The project is a framework for tool-using LLM agents. It has to be usable on a
laptop with a local Ollama model, on a CI runner with no network, and as a
library inside a larger application. The owner's environment is Python-first, and
the framework must be easy to read end-to-end — a learning artefact as much as a
tool.

## Decisions

### 1. Python ≥ 3.11, `src/` layout, setuptools

3.11 is the first release with `tomllib` in the standard library, which is what
lets TOML configuration stay dependency-free; 3.10 reached end of life in
October 2026, so supporting it would buy a conditional-import path and a second
config format for nobody. `src/` layout prevents accidentally importing the
working tree instead of the installed package. setuptools is the default
backend, so no extra build dependency is needed.

### 2. Zero runtime dependencies

`urllib`, `json`, `ast` and `dataclasses` cover everything the core needs.
Rejected: `httpx`/`requests` (nice ergonomics, but a dependency and its tree for
one JSON call), `pydantic` (schema generation and validation are ~100 lines
here, and the JSON schema we need is a subset pydantic would make more complex),
`tenacity` (retry policy is 20 lines and belongs next to the client).

**Consequence:** no automatic HTTP/2, connection pooling, or streaming yet. The
`HttpJsonClient` is the single place to swap in a real client later.

### 3. Tool failures are `ToolResult`s, not exceptions

An agent's value is recovering from a bad tool call. Returning errors to the
model makes the loop resilient and keeps the agent code free of `try/except`.

**Consequence:** callers must check `is_error`; silent failures are possible if
they ignore it. Documented in the README and enforced by tests.

### 4. Type hints + docstrings generate the JSON schema

One source of truth for the signature; no decorator metadata to drift.

**Consequence:** unusable for tools whose signature cannot express the schema
(e.g. dynamic shapes) — the explicit `parameters=` escape hatch covers those.

### 5. Synchronous, single-threaded core

Simplest correct thing; agent runs are I/O bound but sequential, and each step
depends on the previous one.

**Consequence:** no fan-out of tool calls in parallel. Revisited if/when async
is added (roadmap).

### 6. Offline-first testing

`ScriptedProvider` and `EchoProvider` make the whole stack testable without a
model. Tests must never require network access, a download, or an API key.

**Consequence:** provider wire formats are tested against recorded JSON shapes,
not against live servers; a provider API change is caught by integration testing
that lives outside the default suite.

### 7. Secrets are redacted at the trace boundary

Traces are valuable and long-lived, so the writer — not each caller — is
responsible for scrubbing credential-shaped keys.

**Consequence:** a secret nested under an unrecognised key name can still be
written; the key list is a pragmatic allowlist of common names, not a guarantee.

## Alternatives considered

| Alternative | Why not |
| --- | --- |
| Build on LangChain / LlamaIndex | Heavy dependency tree, hides the loop (this project's main teaching value), and couples breaking changes to the framework's own release cycle. |
| Async from day one | Doubles the API surface and test complexity before there is a concurrency requirement. |
| Plugin discovery via entry points | Premature: three providers and a decorator cover the current need; entry points add packaging failure modes. |
| YAML configuration | TOML is stdlib-parseable (`tomllib`, 3.11+) and JSON is available everywhere; YAML would add a dependency. |

## Follow-ups

1. Add streaming support without changing the `complete()` contract (a separate
   `stream()` method on providers).
2. Decide whether `Conversation` trimming becomes summarisation.
3. Revisit dependency-free HTTP if connection reuse becomes measurable.
