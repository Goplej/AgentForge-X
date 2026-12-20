"""Exception hierarchy.

Every error raised on purpose by AgentForge-X derives from
:class:`AgentForgeError`, so callers can write one ``except`` clause and still
keep tool/provider failures distinguishable. Tool *execution* failures are
usually not raised at all -- they are returned to the model as a
:class:`~agentforge_x.types.ToolResult` with ``is_error=True`` so the agent can
recover.
"""

from __future__ import annotations


class AgentForgeError(Exception):
    """Base class for all AgentForge-X errors."""


class ConfigError(AgentForgeError):
    """Invalid or missing configuration (bad provider name, bad value, ...)."""


class UsageError(AgentForgeError):
    """The caller passed arguments that cannot work (e.g. unknown tool name)."""


class ProviderError(AgentForgeError):
    """A model provider failed: network error, HTTP error or malformed reply."""

    def __init__(self, message: str, *, provider: str = "", status_code: int | None = None,
                 body: str = "") -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.body = body

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        parts = [super().__str__()]
        if self.provider:
            parts.append(f"(provider={self.provider})")
        if self.status_code is not None:
            parts.append(f"(status={self.status_code})")
        return " ".join(parts)


class ToolError(AgentForgeError):
    """A tool could not be executed (bad arguments, sandbox violation, ...)."""


class ToolNotFoundError(ToolError):
    """The model asked for a tool that is not registered."""

    def __init__(self, name: str, available: tuple[str, ...] = ()) -> None:
        self.name = name
        self.available = available
        suffix = f" Available: {', '.join(available)}." if available else ""
        super().__init__(f"Unknown tool {name!r}.{suffix}")


class MaxStepsExceeded(AgentForgeError):
    """Raised only in ``strict`` mode when the agent loop hits ``max_steps``."""
