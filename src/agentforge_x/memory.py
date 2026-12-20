"""Conversation memory with size trimming and JSON persistence.

Trimming is deliberate about protocol integrity: a ``role="tool"`` message is
only valid while the assistant message that requested the call is still in the
history, so orphaned tool messages are dropped together with it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .types import Message


class Conversation:
    """An ordered message history, optionally bounded in size."""

    def __init__(
        self,
        messages: Sequence[Message] | None = None,
        *,
        max_messages: int | None = None,
    ) -> None:
        if max_messages is not None and max_messages < 1:
            raise ValueError("max_messages must be positive or None")
        self.max_messages = max_messages
        self._messages: list[Message] = list(messages or [])

    # -- access ------------------------------------------------------------
    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self):
        return iter(self._messages)

    def last(self) -> Message | None:
        return self._messages[-1] if self._messages else None

    # -- mutation ----------------------------------------------------------
    def add(self, message: Message) -> None:
        self._messages.append(message)
        self._trim()

    def extend(self, messages: Iterable[Message]) -> None:
        self._messages.extend(messages)
        self._trim()

    def clear(self) -> None:
        self._messages.clear()

    # -- payload shaping ---------------------------------------------------
    def to_messages(self, system_prompt: str | None = None) -> list[Message]:
        """Return the messages to send to a provider, with the system prompt first."""
        payload: list[Message] = []
        if system_prompt:
            payload.append(Message(role="system", content=system_prompt))
        payload.extend(self._messages)
        return payload

    def transcript(self) -> str:
        lines = []
        for msg in self._messages:
            label = f"{msg.role}:{msg.name}" if msg.name else msg.role
            lines.append(f"[{label}] {msg.content}")
        return "\n".join(lines)

    # -- trimming ----------------------------------------------------------
    def _trim(self) -> None:
        if self.max_messages is None or len(self._messages) <= self.max_messages:
            return
        # Never trim away the leading system message if there is one.
        system = (
            [self._messages[0]]
            if self._messages and self._messages[0].role == "system"
            else []
        )
        body = self._messages[len(system):]
        budget = max(self.max_messages - len(system), 1)
        kept = body[-budget:]
        # Drop tool answers whose requesting assistant message was trimmed.
        kept = self._drop_orphans(kept)
        self._messages = system + kept

    @staticmethod
    def _drop_orphans(messages: list[Message]) -> list[Message]:
        seen: set[str] = set()
        result: list[Message] = []
        for msg in messages:
            if msg.role == "assistant":
                seen.update(call.id for call in msg.tool_calls)
            elif msg.role == "tool":
                if msg.tool_call_id in seen:
                    result.append(msg)
                continue
            result.append(msg)
        return result

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "max_messages": self.max_messages,
            "messages": [m.to_dict() for m in self._messages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Conversation:
        return cls(
            [Message.from_dict(m) for m in data.get("messages", [])],
            max_messages=data.get("max_messages"),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> Conversation:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
