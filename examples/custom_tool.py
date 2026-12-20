"""A custom tool, wired to a real local model.

Start Ollama first, then run:

    ollama pull llama3.1
    python examples/custom_tool.py
"""

from __future__ import annotations

from agentforge_x import Agent, OllamaProvider, ToolRegistry


def main() -> None:
    registry = ToolRegistry()

    @registry.tool()
    def word_count(text: str) -> dict:
        "Count words, lines and characters in a piece of text."
        return {
            "words": len(text.split()),
            "lines": len(text.splitlines()),
            "characters": len(text),
        }

    @registry.tool()
    def reverse(text: str) -> str:
        "Return the text reversed."
        return text[::-1]

    agent = Agent(
        provider=OllamaProvider(model="llama3.1"),
        tools=registry,
        max_steps=4,
    )
    result = agent.run("How many words are in this sentence: the quick brown fox jumps?")

    print(result.answer)
    for tool_result in result.tool_results:
        print(f"  used {tool_result.name}: {tool_result.content}")


if __name__ == "__main__":
    main()
