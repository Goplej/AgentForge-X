"""Ollama provider: local-first, no API key, tool calling supported."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..errors import ProviderError
from ..registry import ToolSpec
from ..types import Completion, Message, ToolCall
from .base import HttpJsonClient, parse_tool_arguments

DEFAULT_OLLAMA_URL = "http://localhost:11434"


class OllamaProvider:
    """Talk to a local (or remote) Ollama server via ``/api/chat``."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_OLLAMA_URL,
        *,
        timeout_s: float = 60.0,
        retries: int = 2,
        client: HttpJsonClient | None = None,
    ) -> None:
        self.model = model
        self.client = client or HttpJsonClient(
            base_url=base_url, provider=self.name, timeout_s=timeout_s, retries=retries
        )

    # -- wire format -------------------------------------------------------
    @staticmethod
    def _encode_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        encoded: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                entry: dict[str, Any] = {"role": "tool", "content": msg.content}
                if msg.name:
                    entry["tool_name"] = msg.name
                encoded.append(entry)
            elif msg.role == "assistant" and msg.tool_calls:
                encoded.append(
                    {
                        "role": "assistant",
                        "content": msg.content,
                        "tool_calls": [
                            {"function": {"name": c.name, "arguments": dict(c.arguments)}}
                            for c in msg.tool_calls
                        ],
                    }
                )
            else:
                encoded.append({"role": msg.role, "content": msg.content})
        return encoded

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._encode_messages(messages),
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if tools:
            payload["tools"] = [spec.to_ollama() for spec in tools]

        data = self.client.post("/api/chat", payload)
        raw_message = data.get("message")
        if not isinstance(raw_message, dict):
            raise ProviderError(
                "Ollama reply is missing the 'message' object", provider=self.name
            )

        calls: list[ToolCall] = []
        for index, raw_call in enumerate(raw_message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            call_name = function.get("name")
            if not call_name:
                raise ProviderError(
                    "Ollama returned a tool call without a function name", provider=self.name
                )
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{index}"),
                    name=str(call_name),
                    arguments=parse_tool_arguments(function.get("arguments"), provider=self.name),
                )
            )

        message = Message(
            role="assistant", content=str(raw_message.get("content") or ""), tool_calls=calls
        )
        usage = {
            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
            "completion_tokens": int(data.get("eval_count") or 0),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return Completion(message=message, usage=usage, raw=data, model=self.model)

    def health_check(self) -> tuple[bool, str]:
        try:
            data = self.client.get("/api/tags")
        except ProviderError as exc:
            return False, str(exc)
        models = [m.get("name", "") for m in data.get("models") or [] if isinstance(m, dict)]
        if self.model and not any(m.split(":")[0] == self.model.split(":")[0] for m in models):
            return True, (
                f"server reachable, but model {self.model!r} was not found. "
                f"Run: ollama pull {self.model}"
            )
        return True, f"server reachable, {len(models)} model(s) installed"
