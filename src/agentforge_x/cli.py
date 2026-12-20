"""Command line interface: ``agentforge-x <command>``."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .agent import Agent
from .config import KNOWN_PROVIDERS, api_key_for, build_provider, load_settings
from .errors import AgentForgeError, ConfigError
from .tools.builtin import make_builtin_registry
from .tracing import JsonlTracer, NullTracer, Tracer

PROG = "agentforge-x"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="Path to .agentforge.toml/.json")
    parser.add_argument("--provider", choices=KNOWN_PROVIDERS, help="Override provider")
    parser.add_argument("--model", help="Override model name")
    parser.add_argument("--base-url", dest="base_url", help="Override provider base URL")
    parser.add_argument("--max-steps", dest="max_steps", type=int, help="Tool-call budget")
    parser.add_argument("--temperature", type=float, help="Sampling temperature (0-2)")
    parser.add_argument("--trace", type=Path, help="Write a JSONL trace to this file")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Sandbox root for file tools (default: workspace_root from config, else '.')",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Run tool-using AI agents with local-first models.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    run = sub.add_parser("run", help="Run a single prompt and print the answer")
    run.add_argument("prompt", nargs="+", help="The prompt to send")
    run.add_argument("--json", action="store_true", help="Print the full result as JSON")
    _add_common(run)

    chat = sub.add_parser("chat", help="Interactive multi-turn chat (Ctrl-D to exit)")
    _add_common(chat)

    tools = sub.add_parser("tools", help="List the tools available to the agent")
    tools.add_argument("--workspace", type=Path, default=Path("."), help="Sandbox root")

    doctor = sub.add_parser("doctor", help="Check configuration and provider connectivity")
    _add_common(doctor)

    init = sub.add_parser("init", help="Scaffold .agentforge.toml and .env.example")
    init.add_argument("directory", nargs="?", default=".", help="Target directory")
    init.add_argument("--force", action="store_true", help="Overwrite existing files")

    return parser


def _settings_from_args(args: argparse.Namespace):
    overrides: dict[str, Any] = {}
    for key in ("provider", "model", "base_url", "max_steps", "temperature"):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return load_settings(path=getattr(args, "config", None), overrides=overrides)


def _resolve_workspace(args: argparse.Namespace, settings) -> Path:
    explicit = getattr(args, "workspace", None)
    if explicit is not None:
        return Path(explicit)
    return Path(settings.workspace_root or ".")


def _make_agent(args: argparse.Namespace) -> Agent:
    settings = _settings_from_args(args)
    trace_path = getattr(args, "trace", None) or settings.trace_path
    tracer: Tracer = JsonlTracer(trace_path) if trace_path else NullTracer()
    registry = make_builtin_registry(_resolve_workspace(args, settings))
    return Agent.from_settings(
        settings,
        tools=registry,
        tracer=tracer,
        on_event=_print_tool_activity if not getattr(args, "json", False) else None,
    )


def _print_tool_activity(kind: str, payload: dict[str, Any]) -> None:
    if kind == "tool_call":
        print(
            f"  -> {payload['name']}({json.dumps(payload['arguments'], ensure_ascii=False)})",
            file=sys.stderr,
        )
    elif kind == "tool_result":
        flag = "error" if payload.get("is_error") else "ok"
        preview = str(payload.get("content", "")).replace("\n", " ")[:120]
        print(f"  <- {payload['name']} [{flag}] {preview}", file=sys.stderr)


def _cmd_run(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("error: prompt must not be empty", file=sys.stderr)
        return 2
    agent = _make_agent(args)
    result = agent.run(prompt)
    if args.json:
        payload = {
            "answer": result.answer,
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "usage": result.usage,
            "tool_results": [r.to_dict() for r in result.tool_results],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(result.answer)
        if result.stop_reason != "final":
            print(f"(stopped: {result.stop_reason} after {result.steps} step(s))", file=sys.stderr)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    agent = _make_agent(args)
    provider = getattr(agent.provider, "model", "")
    print(f"{PROG} {__version__} -- provider={agent.provider.name} model={provider}")
    print("Type a message. 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            line = input("you> ")
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130
        text = line.strip()
        if not text:
            continue
        if text.lower() in ("exit", "quit", ":q"):
            return 0
        result = agent.run(text)
        print(f"agent> {result.answer}\n")
        if result.stop_reason != "final":
            print(f"(stopped: {result.stop_reason})", file=sys.stderr)


def _cmd_tools(args: argparse.Namespace) -> int:
    registry = make_builtin_registry(args.workspace or Path("."))
    print(f"Built-in tools ({len(registry)}):")
    print(registry.describe())
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    workspace = _resolve_workspace(args, settings)
    print(f"{PROG} {__version__}")
    print(f"python        {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"cwd           {Path.cwd()}")
    print(f"workspace     {workspace.resolve()}")
    resolved_key = api_key_for(settings)
    for key, value in settings.as_dict().items():
        if key == "api_key" and not value and resolved_key:
            value = "***set*** (from environment)"
        print(f"{key:<13} {value}")
    provider = build_provider(settings)
    ok, detail = provider.health_check()
    status = "OK" if ok else "FAIL"
    print(f"provider      {settings.provider} -> {status}: {detail}")
    tools = make_builtin_registry(workspace)
    print(f"tools         {len(tools)} built-in: {', '.join(tools.names())}")
    if settings.provider == "fake":
        print("note          'fake' is an offline echo provider, not a real model")
    return 0 if ok else 1


CONFIG_TEMPLATE = """\
# AgentForge-X configuration. Every key can also be set via
# AGENTFORGE_<KEY> environment variables (e.g. AGENTFORGE_MODEL).
provider = "ollama"          # ollama | openai | fake
model = "llama3.1"
# base_url = "http://localhost:11434"
temperature = 0.2
max_tokens = 1024
max_steps = 8
timeout_s = 60.0
workspace_root = "."
# trace_path = "traces/run.jsonl"
"""

ENV_TEMPLATE = """\
# Copy to .env (which is git-ignored) and fill in what you need.
# Ollama needs no key.
AGENTFORGE_PROVIDER=ollama
AGENTFORGE_MODEL=llama3.1
# AGENTFORGE_BASE_URL=http://localhost:11434

# For the OpenAI-compatible provider:
# AGENTFORGE_PROVIDER=openai
# AGENTFORGE_API_KEY=sk-...
# AGENTFORGE_MODEL=gpt-4o-mini
"""


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.directory)
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, content in ((".agentforge.toml", CONFIG_TEMPLATE), (".env.example", ENV_TEMPLATE)):
        path = target / name
        if path.exists() and not args.force:
            print(f"skip {path} (exists; use --force to overwrite)")
            continue
        path.write_text(content, encoding="utf-8")
        written.append(path)
    for path in written:
        print(f"wrote {path}")
    if written:
        print("\nNext: run `agentforge-x doctor` to verify your setup.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = getattr(args, "command", None)

    if command == "init":
        return _cmd_init(args)
    if command is None:
        parser.print_help()
        return 0

    handlers = {
        "run": _cmd_run,
        "chat": _cmd_chat,
        "tools": _cmd_tools,
        "doctor": _cmd_doctor,
    }
    handler = handlers[command]
    try:
        return handler(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except AgentForgeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
