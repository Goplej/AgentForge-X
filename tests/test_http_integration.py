"""End-to-end over a real socket: a fake Ollama server, a real agent run.

This is the test that proves the wire format, the tool round-trip and the HTTP
client all agree with each other -- without downloading a model.
"""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from agentforge_x.agent import Agent
from agentforge_x.providers import OllamaProvider
from agentforge_x.registry import ToolRegistry


class _Handler(BaseHTTPRequestHandler):
    server: _FakeOllamaServer

    def _write_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(payload)

        if len(self.server.requests) == 1:
            self._write_json(
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "add", "arguments": {"a": 2, "b": 3}}}
                        ],
                    },
                    "prompt_eval_count": 11,
                    "eval_count": 3,
                }
            )
        else:
            self._write_json(
                {
                    "message": {"content": "The sum is 5."},
                    "prompt_eval_count": 17,
                    "eval_count": 4,
                }
            )

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self._write_json({"models": [{"name": "llama3.1:latest"}]})

    def log_message(self, *args: Any) -> None:  # silence the default stderr logging
        return


class _FakeOllamaServer(ThreadingHTTPServer):
    daemon_threads = True
    requests: list[dict[str, Any]]


class HttpIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _FakeOllamaServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        host, port = self.server.server_address[:2]
        self.base_url = f"http://{host}:{port}"

    def build_agent(self, provider: OllamaProvider | None = None) -> Agent:
        registry = ToolRegistry()

        @registry.tool()
        def add(a: int, b: int) -> int:
            "Add two integers."
            return a + b

        return Agent(
            provider=provider or OllamaProvider("llama3.1", base_url=self.base_url, timeout_s=5),
            tools=registry,
            max_steps=4,
        )

    def test_tool_round_trip_over_http(self) -> None:
        result = self.build_agent().run("what is 2+3?")

        self.assertEqual(result.answer, "The sum is 5.")
        self.assertEqual(result.stop_reason, "final")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.tool_results[0].content, "5")
        self.assertEqual(result.usage["prompt_tokens"], 28)
        self.assertEqual(result.usage["completion_tokens"], 7)

        first, second = self.server.requests
        # The model was told which tools exist and how they are shaped.
        self.assertEqual(first["tools"][0]["function"]["name"], "add")
        self.assertEqual(first["tools"][0]["function"]["parameters"]["required"], ["a", "b"])
        self.assertFalse(first["stream"])

        # The tool result went back to the model as a `tool` message.
        tool_messages = [m for m in second["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0]["content"], "5")
        self.assertEqual(tool_messages[0]["tool_name"], "add")

    def test_health_check_against_live_server(self) -> None:
        provider = OllamaProvider("llama3.1", base_url=self.base_url, timeout_s=5)
        ok, detail = provider.health_check()
        self.assertTrue(ok)
        self.assertIn("server reachable", detail)

    def test_health_check_flags_a_missing_model(self) -> None:
        provider = OllamaProvider("qwen3", base_url=self.base_url, timeout_s=5)
        ok, detail = provider.health_check()
        self.assertTrue(ok)
        self.assertIn("ollama pull qwen3", detail)

    def test_unreachable_server_raises_provider_error(self) -> None:
        from agentforge_x.errors import ProviderError

        provider = OllamaProvider(
            "llama3.1", base_url="http://127.0.0.1:9", timeout_s=1, retries=0
        )
        with self.assertRaises(ProviderError):
            self.build_agent(provider).run("hello")


if __name__ == "__main__":
    unittest.main()
