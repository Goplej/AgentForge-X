"""Offline providers: make agents testable and demos runnable without a model."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from ..errors import ProviderError
from ..registry import ToolSpec
from ..types import Completion, Message, ToolCall

Step = Message | Completion | Callable[[Sequence[Message]], Message | Completion]


class EchoProvider:
    """Deterministic provider that echoes the last user message.

    Used by ``--provider fake`` and by the CLI tests, so the whole toolchain can
    be exercised with no network and no model download.
    """

    name = "fake"

    def __init__(self, model: str = "echo-1") -> None:
        self.model = model
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Completion:
        self.calls.append(list(messages))
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return Completion(
            message=Message(role="assistant", content=f"echo: {last_user}"),
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            model=self.model,
        )

    def health_check(self) -> tuple[bool, str]:
        return True, "offline echo provider (no network)"


class ScriptedProvider:
    """Replay a fixed script of assistant messages -- the backbone of the tests."""

    name = "scripted"

    def __init__(self, *steps: Step, model: str = "scripted") -> None:
        self.steps: list[Step] = list(steps)
        self.model = model
        self.calls: list[list[Message]] = []
        self._index = 0

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Completion:
        self.calls.append(list(messages))
        if self._index >= len(self.steps):
            raise ProviderError(
                f"ScriptedProvider exhausted after {len(self.steps)} step(s); "
                "add more steps or raise max_steps",
                provider=self.name,
            )
        step = self.steps[self._index]
        self._index += 1
        outcome = step(list(messages)) if callable(step) else step
        if isinstance(outcome, Completion):
            return outcome
        return Completion(message=outcome, model=self.model)

    @property
    def remaining(self) -> int:
        return len(self.steps) - self._index

    def health_check(self) -> tuple[bool, str]:
        return True, f"scripted provider, {self.remaining} step(s) remaining"

    @classmethod
    def final(cls, text: str) -> ScriptedProvider:
        """Convenience: a provider that answers once with ``text``."""
        return cls(Message(role="assistant", content=text))

    @classmethod
    def tool_then_final(
        cls, name: str, arguments: dict, final_text: str, *, call_id: str = "call_1"
    ) -> ScriptedProvider:
        """Convenience: one tool call, then a final answer."""
        first = Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        )
        return cls(first, Message(role="assistant", content=final_text))


def dump_messages(messages: Sequence[Message]) -> str:  # pragma: no cover - debugging helper
    return json.dumps([m.to_dict() for m in messages], indent=2)
