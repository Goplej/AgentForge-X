"""OpenAI-compatible provider (OpenAI, vLLM, LM Studio, OpenRouter, Groq, ...)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..errors import ProviderError
from ..registry import ToolSpec
from ..types import Completion, Message, ToolCall
from .base import HttpJsonClient, parse_tool_arguments

DEFAULT_OPENAI_URL = "https://api.openai.com/v1"


class OpenAICompatProvider:
    """POST ``/chat/completions`` against any OpenAI-compatible endpoint."""

    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_OPENAI_URL,
        *,
        api_key: str = "",
        timeout_s: float = 60.0,
        retries: int = 2,
        client: HttpJsonClient | None = None,
        name: str = "openai",
    ) -> None:
        self.model = model
        self.name = name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or HttpJsonClient(
            base_url=base_url,
            provider=name,
            timeout_s=timeout_s,
            retries=retries,
            headers=headers,
        )

    @staticmethod
    def _encode_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        encoded: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                encoded.append(
                    {
                        "role": "tool",
                        "content": msg.content,
                        "tool_call_id": msg.tool_call_id or "",
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                encoded.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": json.dumps(dict(c.arguments)),
                                },
                            }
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
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [spec.to_openai() for spec in tools]

        data = self.client.post("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("OpenAI-compatible reply has no choices", provider=self.name)
        choice = choices[0] or {}
        raw_message = choice.get("message") or {}
        if not isinstance(raw_message, dict):
            raise ProviderError(
                "OpenAI-compatible reply has a malformed message", provider=self.name
            )

        calls: list[ToolCall] = []
        for index, raw_call in enumerate(raw_message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            call_name = function.get("name")
            if not call_name:
                raise ProviderError(
                    "Provider returned a tool call without a function name", provider=self.name
                )
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{index}"),
                    name=str(call_name),
                    arguments=parse_tool_arguments(function.get("arguments"), provider=self.name),
                )
            )

        message = Message(
            role="assistant",
            content=str(raw_message.get("content") or ""),
            tool_calls=calls,
        )
        usage = {
            "prompt_tokens": int((data.get("usage") or {}).get("prompt_tokens") or 0),
            "completion_tokens": int((data.get("usage") or {}).get("completion_tokens") or 0),
            "total_tokens": int((data.get("usage") or {}).get("total_tokens") or 0),
        }
        return Completion(message=message, usage=usage, raw=data, model=self.model)

    def health_check(self) -> tuple[bool, str]:
        try:
            data = self.client.get("/models")
        except ProviderError as exc:
            return False, str(exc)
        count = len(data.get("data") or [])
        return True, f"endpoint reachable, {count} model(s) listed"
