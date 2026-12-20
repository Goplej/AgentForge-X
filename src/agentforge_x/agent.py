"""The agent loop: prompt -> model -> tools -> model -> answer.

Design rules that matter for reliability:

* every tool failure is returned to the model as an error result, never raised;
* the loop is hard-bounded by ``max_steps`` so a confused model cannot spin
  forever and burn quota;
* the full transcript, per-step usage and every tool result are recorded, so a
  run can be inspected afterwards without re-running it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .config import Settings, build_provider
from .errors import MaxStepsExceeded
from .memory import Conversation
from .providers.base import Provider
from .registry import ToolRegistry
from .tracing import NullTracer, Tracer
from .types import Message, RunResult, ToolResult

DEFAULT_SYSTEM_PROMPT = (
    "You are AgentForge-X, a careful tool-using assistant. "
    "Use the available tools when they can give a factual answer, and never invent tool "
    "output. Call a tool, read its result, then answer the user in plain language. "
    "If a tool reports an error, either adjust the arguments and retry once or explain the "
    "problem honestly."
)

EventHandler = Callable[[str, dict[str, Any]], None]


@dataclass
class Agent:
    """A tool-using agent bound to one provider and one tool registry."""

    provider: Provider
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
    max_steps: int = 8
    temperature: float = 0.2
    max_tokens: int = 1024
    conversation: Conversation = field(default_factory=Conversation)
    tracer: Tracer = field(default_factory=NullTracer)
    on_event: EventHandler | None = None
    strict: bool = False

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    # -- construction ------------------------------------------------------
    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        tools: ToolRegistry | None = None,
        tracer: Tracer | None = None,
        conversation: Conversation | None = None,
        on_event: EventHandler | None = None,
        provider: Provider | None = None,
    ) -> Agent:
        """Build an agent straight from resolved :class:`Settings`."""
        return cls(
            provider=provider or build_provider(settings),
            tools=tools if tools is not None else ToolRegistry(),
            system_prompt=settings.system_prompt or DEFAULT_SYSTEM_PROMPT,
            max_steps=settings.max_steps,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            conversation=conversation or Conversation(),
            tracer=tracer or NullTracer(),
            on_event=on_event,
        )

    # -- run ---------------------------------------------------------------
    def run(
        self,
        prompt: str,
        *,
        max_steps: int | None = None,
        strict: bool | None = None,
    ) -> RunResult:
        """Run one user turn to completion and return the transcript."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        steps_allowed = max_steps if max_steps is not None else self.max_steps
        strict_mode = self.strict if strict is None else strict
        model = getattr(self.provider, "model", "")

        self.conversation.add(Message(role="user", content=prompt))
        self._emit(
            "run_start",
            prompt=prompt,
            provider=self.provider.name,
            model=model,
            max_steps=steps_allowed,
        )

        usage: dict[str, int] = {}
        tool_results: list[ToolResult] = []
        stop_reason = "max_steps"
        answer = ""
        step = 0

        for step in range(1, steps_allowed + 1):
            messages = self.conversation.to_messages(self.system_prompt)
            completion = self.provider.complete(
                messages,
                self.tools.specs(),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            for key, value in completion.usage.items():
                usage[key] = usage.get(key, 0) + int(value)

            message = completion.message
            self.conversation.add(message)
            self._emit(
                "assistant",
                step=step,
                content=message.content,
                tool_calls=[c.to_dict() for c in message.tool_calls],
                usage=completion.usage,
            )

            if not message.tool_calls:
                answer = message.content
                stop_reason = "final"
                break

            for call in message.tool_calls:
                self._emit("tool_call", step=step, name=call.name, arguments=dict(call.arguments))
                result = replace(self.tools.call(call.name, call.arguments), call_id=call.id)
                tool_results.append(result)
                self.conversation.add(
                    Message(
                        role="tool",
                        content=result.content,
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
                self._emit(
                    "tool_result",
                    step=step,
                    name=call.name,
                    is_error=result.is_error,
                    content=result.content,
                )

        if stop_reason == "max_steps":
            if strict_mode:
                self._finish("max_steps", step, usage)
                raise MaxStepsExceeded(
                    f"Agent did not finish within {steps_allowed} step(s). "
                    "Raise max_steps or simplify the task."
                )
            answer = self._last_assistant_text() or (
                f"Stopped after {steps_allowed} step(s) without a final answer."
            )

        self._finish(stop_reason, step, usage)
        return RunResult(
            answer=answer,
            stop_reason=stop_reason,
            steps=step,
            messages=list(self.conversation.messages),
            tool_results=tool_results,
            usage=usage,
        )

    def reset(self) -> None:
        """Forget the conversation (keeps provider, tools and settings)."""
        self.conversation.clear()

    # -- helpers -----------------------------------------------------------
    def _last_assistant_text(self) -> str:
        for message in reversed(self.conversation.messages):
            if message.role == "assistant" and message.content.strip():
                return message.content
        return ""

    def _emit(self, kind: str, **payload: Any) -> None:
        self.tracer.event(kind, **payload)
        if self.on_event is not None:
            # Observers must never be able to break a run.
            with contextlib.suppress(Exception):
                self.on_event(kind, payload)

    def _finish(self, stop_reason: str, steps: int, usage: dict[str, int]) -> None:
        # The tracer is owned by the caller, not by a single run: ``chat`` reuses
        # one agent (and one tracer) across turns, so closing here would silently
        # drop every trace after the first turn.
        self._emit("run_end", stop_reason=stop_reason, steps=steps, usage=usage)


def run_once(
    prompt: str,
    *,
    settings: Settings,
    tools: Sequence[Any] | None = None,
    tracer: Tracer | None = None,
) -> RunResult:  # pragma: no cover - thin convenience wrapper
    """One-shot helper for scripts: ``run_once("hi", settings=load_settings())``."""
    registry = ToolRegistry()
    for factory in tools or ():
        factory(registry)
    agent = Agent.from_settings(settings, tools=registry, tracer=tracer)
    return agent.run(prompt)
