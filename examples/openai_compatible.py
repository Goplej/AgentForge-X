"""Use an OpenAI-compatible endpoint (OpenAI, LM Studio, vLLM, OpenRouter, ...).

    export AGENTFORGE_API_KEY=sk-...
    python examples/openai_compatible.py

Point it at a local server by also setting AGENTFORGE_BASE_URL, e.g.
http://localhost:1234/v1 for LM Studio.
"""

from __future__ import annotations

from agentforge_x import Agent, load_settings
from agentforge_x.tools import make_builtin_registry


def main() -> None:
    settings = load_settings(overrides={"provider": "openai", "model": "gpt-4o-mini"})
    agent = Agent.from_settings(settings, tools=make_builtin_registry("."))

    result = agent.run("What time is it in UTC? Use the current_time tool.")
    print(result.answer)
    print(f"(steps: {result.steps}, tools used: {[r.name for r in result.tool_results]})")


if __name__ == "__main__":
    main()
