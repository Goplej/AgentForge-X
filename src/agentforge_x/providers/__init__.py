"""Model providers."""

from __future__ import annotations

from .base import HttpJsonClient, Provider, parse_tool_arguments
from .fake import EchoProvider, ScriptedProvider
from .ollama import DEFAULT_OLLAMA_URL, OllamaProvider
from .openai_compat import DEFAULT_OPENAI_URL, OpenAICompatProvider

__all__ = [
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_URL",
    "EchoProvider",
    "HttpJsonClient",
    "OllamaProvider",
    "OpenAICompatProvider",
    "Provider",
    "ScriptedProvider",
    "parse_tool_arguments",
]
