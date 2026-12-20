"""JSONL tracing and secret redaction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentforge_x.agent import Agent
from agentforge_x.providers import ScriptedProvider
from agentforge_x.registry import ToolRegistry
from agentforge_x.tracing import JsonlTracer, NullTracer, redact


class RedactionTests(unittest.TestCase):
    def test_flat_and_nested_keys_are_redacted(self) -> None:
        payload = {
            "api_key": "sk-live",
            "outer": {"Authorization": "Bearer x", "nested": [{"token": "t"}]},
            "model": "llama3.1",
        }
        cleaned = redact(payload)
        self.assertEqual(cleaned["api_key"], "***redacted***")
        self.assertEqual(cleaned["outer"]["Authorization"], "***redacted***")
        self.assertEqual(cleaned["outer"]["nested"][0]["token"], "***redacted***")
        self.assertEqual(cleaned["model"], "llama3.1")

    def test_dash_and_case_variants(self) -> None:
        self.assertEqual(redact({"API-KEY": "x"})["API-KEY"], "***redacted***")

    def test_scalars_pass_through(self) -> None:
        self.assertEqual(redact("plain"), "plain")
        self.assertEqual(redact(5), 5)


class JsonlTracerTests(unittest.TestCase):
    def test_writes_one_json_object_per_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "trace.jsonl"
            tracer = JsonlTracer(path, run_id="run-1")
            tracer.event("run_start", prompt="hi", api_key="sk-secret")
            tracer.event("run_end", stop_reason="final")
            tracer.close()

            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertEqual(first["event"], "run_start")
            self.assertEqual(first["run_id"], "run-1")
            self.assertEqual(first["api_key"], "***redacted***")
            self.assertIn("ts", first)

    def test_read_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            tracer = JsonlTracer(path)
            tracer.event("a", value=1)
            tracer.event("b", value=2)
            events = tracer.read_events()
            self.assertEqual([e["event"] for e in events], ["a", "b"])
            self.assertEqual(events[1]["value"], 2)

    def test_closed_tracer_ignores_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            tracer = JsonlTracer(path)
            tracer.event("a")
            tracer.close()
            tracer.event("b")
            self.assertEqual([e["event"] for e in tracer.read_events()], ["a"])

    def test_read_events_on_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(JsonlTracer(Path(tmp) / "absent.jsonl").read_events(), [])

    def test_null_tracer_is_a_no_op(self) -> None:
        tracer = NullTracer()
        self.assertIsNone(tracer.event("anything", value=1))
        self.assertIsNone(tracer.close())


class AgentTracingIntegrationTests(unittest.TestCase):
    def test_full_run_is_recorded(self) -> None:
        registry = ToolRegistry()

        @registry.tool()
        def add(a: int, b: int) -> int:
            "Add."
            return a + b

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            tracer = JsonlTracer(path)
            agent = Agent(
                provider=ScriptedProvider.tool_then_final("add", {"a": 2, "b": 2}, "4"),
                tools=registry,
                tracer=tracer,
            )
            agent.run("what is 2+2")

            events = tracer.read_events()
            kinds = [e["event"] for e in events]
            self.assertEqual(
                kinds,
                ["run_start", "assistant", "tool_call", "tool_result", "assistant", "run_end"],
            )
            self.assertEqual({e["run_id"] for e in events}, {tracer.run_id})
            result_event = next(e for e in events if e["event"] == "tool_result")
            self.assertEqual(result_event["content"], "4")
            end_event = events[-1]
            self.assertEqual(end_event["stop_reason"], "final")


if __name__ == "__main__":
    unittest.main()
