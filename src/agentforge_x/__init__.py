"""AgentForge-X: a small, zero-dependency framework for tool-using AI agents."""

from __future__ import annotations

import logging

from .agent import Agent
from .config import Settings, load_settings
from .errors import (
    AgentForgeError,
    ConfigError,
    ProviderError,
    ToolError,
    ToolNotFoundError,
)
from .memory import Conversation
from .providers import (
    EchoProvider,
    OllamaProvider,
    OpenAICompatProvider,
    Provider,
    ScriptedProvider,
)
from .registry import ToolRegistry, ToolSpec
from .tracing import JsonlTracer, NullTracer
from .types import Completion, Message, RunResult, ToolCall, ToolResult

__version__ = "0.1.0"

# Library code should never print to stderr unless the application opts in.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Agent",
    "AgentForgeError",
    "Completion",
    "ConfigError",
    "Conversation",
    "EchoProvider",
    "JsonlTracer",
    "Message",
    "NullTracer",
    "OllamaProvider",
    "OpenAICompatProvider",
    "Provider",
    "ProviderError",
    "RunResult",
    "ScriptedProvider",
    "Settings",
    "ToolCall",
    "ToolError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "__version__",
    "load_settings",
]
