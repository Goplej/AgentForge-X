"""Agent loop behaviour: tool rounds, budgets, error recovery, observers."""

from __future__ import annotations

import unittest
from typing import Any

from agentforge_x.agent import Agent
from agentforge_x.errors import MaxStepsExceeded, ProviderError
from agentforge_x.memory import Conversation
from agentforge_x.providers import ScriptedProvider
from agentforge_x.registry import ToolRegistry
from agentforge_x.types import Message, ToolCall


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool()
    def add(a: int, b: int) -> int:
        "Add two integers."
        return a + b

    @registry.tool()
    def explode() -> str:
        "Always raises."
        raise ValueError("boom")

    return registry


def tool_call_message(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> Message:
    return Message(
        role="assistant", tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)]
    )


class AgentLoopTests(unittest.TestCase):
    def test_single_step_final_answer(self) -> None:
        agent = Agent(provider=ScriptedProvider.final("hello there"), tools=build_registry())
        result = agent.run("say hi")
        self.assertEqual(result.answer, "hello there")
        self.assertEqual(result.stop_reason, "final")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.tool_results, [])
        self.assertTrue(result.finished)

    def test_tool_round_then_answer(self) -> None:
        provider = ScriptedProvider.tool_then_final("add", {"a": 2, "b": 3}, "the sum is 5")
        agent = Agent(provider=provider, tools=build_registry())
        result = agent.run("2+3?")

        self.assertEqual(result.answer, "the sum is 5")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(result.tool_results), 1)
        self.assertEqual(result.tool_results[0].call_id, "call_1")
        self.assertEqual(result.tool_results[0].content, "5")

        tool_messages = [m for m in result.messages if m.role == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].tool_call_id, "call_1")
        self.assertEqual(tool_messages[0].name, "add")

    def test_tool_error_is_reported_to_the_model(self) -> None:
        seen: dict[str, str] = {}

        def second_step(messages: list[Message]) -> Message:
            seen["last"] = messages[-1].content
            return Message(role="assistant", content="the tool failed")

        provider = ScriptedProvider(tool_call_message("explode", {}), second_step)
        agent = Agent(provider=provider, tools=build_registry())
        result = agent.run("try it")

        self.assertEqual(result.answer, "the tool failed")
        self.assertTrue(result.tool_results[0].is_error)
        self.assertIn("ValueError", seen["last"])

    def test_unknown_tool_is_reported_and_loop_continues(self) -> None:
        provider = ScriptedProvider(
            tool_call_message("does_not_exist", {}), Message(role="assistant", content="ok")
        )
        agent = Agent(provider=provider, tools=build_registry())
        result = agent.run("go")
        self.assertTrue(result.tool_results[0].is_error)
        self.assertIn("Unknown tool", result.tool_results[0].content)
        self.assertEqual(result.answer, "ok")

    def test_max_steps_stops_the_loop(self) -> None:
        provider = ScriptedProvider(
            tool_call_message("add", {"a": 1, "b": 1}, "call_1"),
            tool_call_message("add", {"a": 2, "b": 2}, "call_2"),
        )
        agent = Agent(provider=provider, tools=build_registry(), max_steps=2)
        result = agent.run("loop forever")
        self.assertEqual(result.stop_reason, "max_steps")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(result.tool_results), 2)
        self.assertIn("Stopped after 2 step", result.answer)

    def test_strict_mode_raises_on_exhaustion(self) -> None:
        provider = ScriptedProvider(
            tool_call_message("add", {"a": 1, "b": 1}, "call_1"),
            tool_call_message("add", {"a": 2, "b": 2}, "call_2"),
        )
        agent = Agent(provider=provider, tools=build_registry(), max_steps=1, strict=True)
        with self.assertRaises(MaxStepsExceeded):
            agent.run("loop")

    def test_per_run_step_budget_overrides_default(self) -> None:
        provider = ScriptedProvider(
            tool_call_message("add", {"a": 1, "b": 1}, "call_1"),
            Message(role="assistant", content="done"),
        )
        agent = Agent(provider=provider, tools=build_registry(), max_steps=5)
        result = agent.run("one step", max_steps=1)
        self.assertEqual(result.stop_reason, "max_steps")
        self.assertEqual(result.steps, 1)

    def test_usage_is_accumulated(self) -> None:
        from agentforge_x.types import Completion

        provider = ScriptedProvider(
            Completion(
                message=tool_call_message("add", {"a": 1, "b": 1}),
                usage={"prompt_tokens": 10, "completion_tokens": 2},
            ),
            Completion(
                message=Message(role="assistant", content="done"),
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            ),
        )
        agent = Agent(provider=provider, tools=build_registry())
        result = agent.run("count tokens")
        self.assertEqual(result.usage["prompt_tokens"], 15)
        self.assertEqual(result.usage["completion_tokens"], 5)

    def test_system_prompt_is_sent_first(self) -> None:
        provider = ScriptedProvider.final("ok")
        agent = Agent(provider=provider, tools=build_registry(), system_prompt="be terse")
        agent.run("hi")
        first = provider.calls[0][0]
        self.assertEqual(first.role, "system")
        self.assertEqual(first.content, "be terse")

    def test_events_are_emitted_in_order(self) -> None:
        events: list[str] = []
        provider = ScriptedProvider.tool_then_final("add", {"a": 1, "b": 2}, "3")
        agent = Agent(
            provider=provider, tools=build_registry(), on_event=lambda kind, _: events.append(kind)
        )
        agent.run("1+2")
        self.assertEqual(
            events, ["run_start", "assistant", "tool_call", "tool_result", "assistant", "run_end"]
        )

    def test_failing_observer_does_not_break_the_run(self) -> None:
        def boom(kind: str, payload: dict[str, Any]) -> None:
            raise RuntimeError("observer bug")

        agent = Agent(provider=ScriptedProvider.final("ok"), tools=build_registry(), on_event=boom)
        self.assertEqual(agent.run("hi").answer, "ok")

    def test_conversation_persists_between_runs(self) -> None:
        provider = ScriptedProvider.final("first"), ScriptedProvider.final("second")
        conversation = Conversation()
        agent = Agent(provider=provider[0], tools=build_registry(), conversation=conversation)
        agent.run("one")
        agent2 = Agent(provider=provider[1], tools=build_registry(), conversation=conversation)
        agent2.run("two")

        self.assertEqual(len(conversation), 4)
        contents = [m.content for m in conversation]
        self.assertEqual(contents, ["one", "first", "two", "second"])

    def test_reset_clears_history(self) -> None:
        conversation = Conversation()
        agent = Agent(
            provider=ScriptedProvider.final("a"), tools=build_registry(), conversation=conversation
        )
        agent.run("hi")
        agent.reset()
        self.assertEqual(len(conversation), 0)

    def test_empty_prompt_is_rejected(self) -> None:
        agent = Agent(provider=ScriptedProvider.final("x"), tools=build_registry())
        with self.assertRaises(ValueError):
            agent.run("   ")

    def test_invalid_construction_values(self) -> None:
        with self.assertRaises(ValueError):
            Agent(provider=ScriptedProvider.final("x"), max_steps=0)
        with self.assertRaises(ValueError):
            Agent(provider=ScriptedProvider.final("x"), temperature=5.0)

    def test_provider_exhaustion_propagates(self) -> None:
        agent = Agent(provider=ScriptedProvider(), tools=build_registry())
        with self.assertRaises(ProviderError):
            agent.run("hi")

    def test_run_does_not_close_the_caller_tracer(self) -> None:
        class RecordingTracer:
            def __init__(self) -> None:
                self.events: list[str] = []
                self.closed = False

            def event(self, kind: str, **payload: Any) -> None:
                self.events.append(kind)

            def close(self) -> None:
                self.closed = True

        tracer = RecordingTracer()
        provider = ScriptedProvider(
            Message(role="assistant", content="one"), Message(role="assistant", content="two")
        )
        agent = Agent(provider=provider, tools=build_registry(), tracer=tracer)
        agent.run("first")
        agent.run("second")

        self.assertFalse(tracer.closed, "the tracer is owned by the caller")
        self.assertEqual(tracer.events.count("run_start"), 2)
        self.assertEqual(tracer.events.count("run_end"), 2)

    def test_transcript_renders_tool_calls(self) -> None:
        provider = ScriptedProvider.tool_then_final("add", {"a": 1, "b": 2}, "3")
        result = Agent(provider=provider, tools=build_registry()).run("1+2")
        text = result.transcript()
        self.assertIn("[user] 1+2", text)
        self.assertIn("-> add({'a': 1, 'b': 2})", text)
        self.assertIn("[tool:add] 3", text)


if __name__ == "__main__":
    unittest.main()
