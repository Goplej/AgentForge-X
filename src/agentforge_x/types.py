"""Core data structures shared by providers, the agent loop and the CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]

_VALID_ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}


@dataclass(frozen=True)
class ToolResult:
    """The outcome of executing a :class:`ToolCall`."""

    call_id: str
    name: str
    content: str
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "content": self.content,
            "is_error": self.is_error,
        }


@dataclass
class Message:
    """One chat message.

    ``tool_calls`` is set on assistant messages that ask for tools;
    ``tool_call_id`` is set on ``role="tool"`` messages that answer one.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"Invalid role {self.role!r}; expected one of {_VALID_ROLES}")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("A tool message requires tool_call_id")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.name:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        calls = [
            ToolCall(
                id=str(c.get("id", f"call_{i}")),
                name=str(c["name"]),
                arguments=dict(c.get("arguments") or {}),
            )
            for i, c in enumerate(data.get("tool_calls") or [])
        ]
        return cls(
            role=data["role"],
            content=str(data.get("content") or ""),
            tool_calls=calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class Completion:
    """A provider reply: the assistant message plus usage accounting."""

    message: Message
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    model: str = ""


@dataclass
class RunResult:
    """Outcome of :meth:`agentforge_x.Agent.run`."""

    answer: str
    stop_reason: str
    steps: int
    messages: list[Message]
    tool_results: list[ToolResult] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.stop_reason == "final"

    def transcript(self) -> str:
        """Render the conversation as plain text, useful for logs and tests."""
        lines: list[str] = []
        for msg in self.messages:
            label = msg.role
            if msg.name:
                label = f"{label}:{msg.name}"
            text = msg.content.strip()
            lines.append(f"[{label}] {text}")
            for call in msg.tool_calls:
                lines.append(f"  -> {call.name}({dict(call.arguments)})")
        return "\n".join(lines)


def messages_to_dicts(messages: Sequence[Message]) -> list[dict[str, Any]]:
    return [m.to_dict() for m in messages]
