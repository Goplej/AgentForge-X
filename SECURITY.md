# Security policy

AgentForge-X runs model-generated tool calls, so treat it as code that executes
instructions written by a third party. Two risks dominate:

1. **Prompt injection** — text from files, web pages or tool output can instruct
   the model to call tools you did not intend.
2. **Credential handling** — the process holds provider API keys.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

- Use GitHub's [private vulnerability reporting](https://github.com/Goplej/AgentForge-X/security/advisories/new), or
- Contact the maintainer ([@Goplej](https://github.com/Goplej)) privately.

Include: affected version, a minimal reproduction, and the impact you believe it
has. Expect an initial response within 7 days and a fix or mitigation plan within
30 days for confirmed issues. Credit is given in the advisory unless you prefer
otherwise.

**Never paste a real API key, token, or private data into an issue.** If a key was
exposed, rotate it first — deleting the message is not enough.

## Scope

In scope:

- Sandbox escapes in `read_text_file` / `list_directory` / `resolve_within`
  (path traversal, absolute paths, symlinks, races).
- Code execution through `calculator` or any path that reaches `eval`/`exec`.
- Secret leakage into traces, logs or CLI output.
- Crashes reachable from a malicious provider response.

Out of scope:

- Vulnerabilities in Ollama, OpenAI or other model servers.
- Prompt injection that results *only* in an unwanted but permitted tool call
  (that is a model-behaviour issue; capability limits are the mitigation).
- Anything requiring an attacker to already control the Python process.

## How the framework limits blast radius

- Tool arguments are validated against the derived schema; unknown arguments are
  dropped, missing ones produce an error result.
- File tools are confined to a workspace root; `..`, absolute paths outside the
  root and symlink escapes are rejected.
- `calculator` evaluates an AST whitelist — `Call`, `Attribute`, `Name`,
  comprehensions and lambdas are rejected before evaluation.
- Tool output is truncated to keep one tool from flooding the context.
- `max_steps` bounds how many model turns a run can consume.
- Trace writing redacts keys named like credentials (`api_key`, `token`,
  `authorization`, `password`, `secret`, ...).
- Configuration errors fail before any network request is made.

## Deploying safely

- Keep `workspace_root` pointed at a directory that contains nothing you would
  not hand to the model.
- Prefer a scoped key with a spending limit; a leak then has a bounded cost.
- Keep `.env` out of version control (it is in `.gitignore` by default).
- Run untrusted agents in a container without host mounts when tools can write
  or fetch data.
