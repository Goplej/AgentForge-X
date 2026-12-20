"""Provider wire formats, HTTP retry policy and error mapping."""

from __future__ import annotations

import io
import unittest
import urllib.error
from typing import Any

from agentforge_x.errors import ProviderError
from agentforge_x.providers import (
    EchoProvider,
    HttpJsonClient,
    OllamaProvider,
    OpenAICompatProvider,
    ScriptedProvider,
    parse_tool_arguments,
)
from agentforge_x.registry import ToolSpec
from agentforge_x.types import Message, ToolCall


class StubClient:
    """Stand-in for HttpJsonClient: records payloads, replays canned replies."""

    def __init__(self, *responses: dict[str, Any]) -> None:
        self.responses = list(responses)
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.gets: list[str] = []
        self.headers: dict[str, str] = {}

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.posts.append((path, payload))
        return self.responses.pop(0)

    def get(self, path: str) -> dict[str, Any]:
        self.gets.append(path)
        return {"models": [{"name": "llama3.1:latest"}]}


def tool_spec() -> ToolSpec:
    return ToolSpec(
        name="add",
        description="Add two integers.",
        parameters={"type": "object", "properties": {"a": {"type": "integer"}}},
        fn=lambda a: a,
    )


class OllamaHeaderTests(unittest.TestCase):
    def test_request_shape(self) -> None:
        client = StubClient({"message": {"content": "hi"}})
        provider = OllamaProvider("llama3.1", client=client)
        provider.complete(
            [Message(role="user", content="hello")], [tool_spec()], temperature=0.3, max_tokens=64
        )

        path, payload = client.posts[0]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(payload["model"], "llama3.1")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["temperature"], 0.3)
        self.assertEqual(payload["options"]["num_predict"], 64)
        self.assertEqual(payload["tools"][0]["function"]["name"], "add")

    def test_tool_messages_carry_tool_name(self) -> None:
        client = StubClient({"message": {"content": "done"}})
        provider = OllamaProvider("m", client=client)
        provider.complete(
            [
                Message(
                    role="assistant", tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1})]
                ),
                Message(role="tool", content="1", tool_call_id="c1", name="add"),
            ]
        )
        payload = client.posts[0][1]
        self.assertEqual(payload["messages"][0]["tool_calls"][0]["function"]["arguments"], {"a": 1})
        self.assertEqual(payload["messages"][1]["tool_name"], "add")

    def test_response_parsing(self) -> None:
        client = StubClient(
            {
                "message": {
                    "content": "let me check",
                    "tool_calls": [{"function": {"name": "add", "arguments": {"a": 1, "b": 2}}}],
                },
                "prompt_eval_count": 12,
                "eval_count": 4,
            }
        )
        completion = OllamaProvider("m", client=client).complete(
            [Message(role="user", content="x")]
        )
        self.assertEqual(completion.message.content, "let me check")
        self.assertEqual(completion.message.tool_calls[0].name, "add")
        self.assertEqual(completion.message.tool_calls[0].arguments, {"a": 1, "b": 2})
        self.assertEqual(completion.usage["total_tokens"], 16)

    def test_missing_message_is_an_error(self) -> None:
        with self.assertRaises(ProviderError):
            OllamaProvider("m", client=StubClient({})).complete([Message(role="user", content="x")])

    def test_nameless_tool_call_is_an_error(self) -> None:
        client = StubClient({"message": {"tool_calls": [{"function": {"arguments": {}}}]}})
        with self.assertRaises(ProviderError):
            OllamaProvider("m", client=client).complete([Message(role="user", content="x")])

    def test_health_check_reports_missing_model(self) -> None:
        ok, detail = OllamaProvider("qwen3", client=StubClient()).health_check()
        self.assertTrue(ok)
        self.assertIn("ollama pull qwen3", detail)


class OpenAICompatTests(unittest.TestCase):
    def test_request_shape_and_auth_header(self) -> None:
        provider = OpenAICompatProvider("gpt-4o-mini", base_url="http://x/v1", api_key="sk-1")
        self.assertEqual(provider.client.headers["Authorization"], "Bearer sk-1")

        client = StubClient({"choices": [{"message": {"content": "hi"}}]})
        provider = OpenAICompatProvider("m", client=client)
        provider.complete([Message(role="user", content="x")], [tool_spec()])
        path, payload = client.posts[0]
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(payload["tools"][0]["function"]["name"], "add")

    def test_tool_arguments_are_json_strings_on_the_wire(self) -> None:
        client = StubClient({"choices": [{"message": {"content": "done"}}]})
        OpenAICompatProvider("m", client=client).complete(
            [
                Message(
                    role="assistant", tool_calls=[ToolCall(id="c9", name="add", arguments={"a": 1})]
                ),
            ]
        )
        encoded = client.posts[0][1]["messages"][0]["tool_calls"][0]
        self.assertEqual(encoded["id"], "c9")
        self.assertEqual(encoded["function"]["arguments"], '{"a": 1}')

    def test_response_parsing_with_string_arguments(self) -> None:
        client = StubClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "add", "arguments": '{"a": 4, "b": 5}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
        )
        completion = OpenAICompatProvider("m", client=client).complete(
            [Message(role="user", content="x")]
        )
        call = completion.message.tool_calls[0]
        self.assertEqual(call.id, "call_abc")
        self.assertEqual(call.arguments, {"a": 4, "b": 5})
        self.assertEqual(completion.usage["total_tokens"], 10)

    def test_malformed_arguments_raise(self) -> None:
        client = StubClient(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "add", "arguments": "{not json"}},
                            ]
                        }
                    }
                ],
            }
        )
        with self.assertRaises(ProviderError):
            OpenAICompatProvider("m", client=client).complete([Message(role="user", content="x")])

    def test_provider_name_is_used_in_errors(self) -> None:
        provider = OpenAICompatProvider("m", client=StubClient({"choices": []}), name="groq")
        self.assertEqual(provider.name, "groq")
        with self.assertRaises(ProviderError) as ctx:
            provider.complete([Message(role="user", content="x")])
        self.assertIn("groq", str(ctx.exception))

    def test_no_choices_raise(self) -> None:
        with self.assertRaises(ProviderError):
            OpenAICompatProvider("m", client=StubClient({"choices": []})).complete(
                [Message(role="user", content="x")]
            )


class ParseArgumentsTests(unittest.TestCase):
    def test_dict_passthrough(self) -> None:
        self.assertEqual(parse_tool_arguments({"a": 1}, provider="t"), {"a": 1})

    def test_json_string(self) -> None:
        self.assertEqual(parse_tool_arguments('{"a": 1}', provider="t"), {"a": 1})

    def test_empty_values(self) -> None:
        self.assertEqual(parse_tool_arguments(None, provider="t"), {})
        self.assertEqual(parse_tool_arguments("", provider="t"), {})

    def test_invalid_json(self) -> None:
        with self.assertRaises(ProviderError):
            parse_tool_arguments("{oops", provider="t")

    def test_non_object_json(self) -> None:
        with self.assertRaises(ProviderError):
            parse_tool_arguments("[1, 2]", provider="t")

    def test_unsupported_type(self) -> None:
        with self.assertRaises(ProviderError):
            parse_tool_arguments(42, provider="t")


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class HttpJsonClientTests(unittest.TestCase):
    def make_client(self, **kwargs: Any) -> tuple[HttpJsonClient, list[float]]:
        sleeps: list[float] = []
        client = HttpJsonClient("http://localhost:1", provider="test", **kwargs)
        client.sleep = sleeps.append  # type: ignore[method-assign]
        return client, sleeps

    def test_retries_5xx_then_succeeds(self) -> None:
        from unittest import mock

        client, sleeps = self.make_client(retries=1)
        error = urllib.error.HTTPError("http://x", 503, "down", {}, io.BytesIO(b"nope"))
        with mock.patch(
            "urllib.request.urlopen", side_effect=[error, FakeResponse(b'{"ok": true}')]
        ):
            data = client.post("/x", {"a": 1})
        self.assertEqual(data, {"ok": True})
        self.assertEqual(len(sleeps), 1)

    def test_does_not_retry_4xx(self) -> None:
        from unittest import mock

        client, sleeps = self.make_client(retries=3)
        error = urllib.error.HTTPError("http://x", 401, "bad key", {}, io.BytesIO(b"denied"))
        with (
            mock.patch("urllib.request.urlopen", side_effect=error),
            self.assertRaises(ProviderError) as ctx,
        ):
            client.post("/x", {})
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertIn("denied", str(ctx.exception))
        self.assertEqual(sleeps, [])

    def test_retries_network_errors_then_fails(self) -> None:
        from unittest import mock

        client, sleeps = self.make_client(retries=2)
        with (
            mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")),
            self.assertRaises(ProviderError) as ctx,
        ):
            client.get("/tags")
        self.assertIn("reachable", str(ctx.exception))
        self.assertEqual(len(sleeps), 2)

    def test_invalid_json_body(self) -> None:
        from unittest import mock

        client, _ = self.make_client()
        with (
            mock.patch("urllib.request.urlopen", return_value=FakeResponse(b"<html>oops")),
            self.assertRaises(ProviderError) as ctx,
        ):
            client.get("/tags")
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_empty_body_is_an_empty_dict(self) -> None:
        from unittest import mock

        client, _ = self.make_client()
        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(b"")):
            self.assertEqual(client.get("/tags"), {})

    def test_error_field_in_body_is_an_error(self) -> None:
        from unittest import mock

        client, _ = self.make_client()
        with (
            mock.patch("urllib.request.urlopen", return_value=FakeResponse(b'{"error": "bad"}')),
            self.assertRaises(ProviderError),
        ):
            client.get("/tags")


class OfflineProviderTests(unittest.TestCase):
    def test_echo_provider(self) -> None:
        provider = EchoProvider()
        completion = provider.complete([Message(role="user", content="ping")])
        self.assertEqual(completion.message.content, "echo: ping")
        self.assertTrue(provider.health_check()[0])

    def test_scripted_provider_runs_out(self) -> None:
        provider = ScriptedProvider.final("one")
        provider.complete([Message(role="user", content="x")])
        with self.assertRaises(ProviderError):
            provider.complete([Message(role="user", content="y")])

    def test_scripted_provider_accepts_callable_steps(self) -> None:
        provider = ScriptedProvider(lambda messages: Message(role="assistant", content="dynamic"))
        self.assertEqual(
            provider.complete([Message(role="user", content="x")]).message.content, "dynamic"
        )
        self.assertEqual(provider.remaining, 0)


if __name__ == "__main__":
    unittest.main()
