"""Record a trace of a run: inspect every step, tool call and token count.

    python examples/tracing.py
    cat traces/demo.jsonl | head -3
"""

from __future__ import annotations

from agentforge_x import Agent, JsonlTracer, ScriptedProvider
from agentforge_x.tools import make_builtin_registry


def main() -> None:
    tracer = JsonlTracer("traces/demo.jsonl")
    agent = Agent(
        provider=ScriptedProvider.tool_then_final(
            "calculator", {"expression": "(2 + 3) * 4 ** 2"}, "That is 80."
        ),
        tools=make_builtin_registry("."),
        tracer=tracer,
    )
    agent.run("What is (2 + 3) * 4 ** 2?")
    print(f"trace written to {tracer.path}")


if __name__ == "__main__":
    main()
