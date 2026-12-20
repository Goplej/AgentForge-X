"""Offline demo: runs with no model, no network, no API key.

    python examples/basic_agent.py
"""

from __future__ import annotations

from agentforge_x import Agent, ScriptedProvider, ToolRegistry


def main() -> None:
    registry = ToolRegistry()

    @registry.tool()
    def add(a: int, b: int) -> int:
        "Add two integers and return the sum."
        return a + b

    # A scripted provider replays a fixed conversation: one tool call, then an
    # answer. Real providers (Ollama, OpenAI-compatible) are drop-in swaps.
    provider = ScriptedProvider.tool_then_final(
        "add", {"a": 19, "b": 23}, "The answer is 42."
    )

    agent = Agent(
        provider=provider,
        tools=registry,
        system_prompt="You are a calculator assistant.",
    )
    result = agent.run("What is 19 + 23?")

    print(result.transcript())
    print()
    print(f"answer     : {result.answer}")
    print(f"stop_reason: {result.stop_reason}")
    print(f"steps      : {result.steps}")
    print(f"tools      : {[r.content for r in result.tool_results]}")


if __name__ == "__main__":
    main()
