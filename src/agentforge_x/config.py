"""Configuration loading and provider construction.

Precedence, highest first: explicit overrides -> environment -> config file ->
built-in defaults. Unknown keys are an error rather than a silent no-op, so a
typo in ``.agentforge.toml`` fails loudly instead of being ignored.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .providers.base import Provider
from .providers.fake import EchoProvider
from .providers.ollama import DEFAULT_OLLAMA_URL, OllamaProvider
from .providers.openai_compat import DEFAULT_OPENAI_URL, OpenAICompatProvider

ENV_PREFIX = "AGENTFORGE_"
CONFIG_FILENAMES = (".agentforge.toml", "agentforge.toml", ".agentforge.json", "agentforge.json")

#: Providers that speak the OpenAI wire format, with their default base URL and
#: the environment variables that may hold an API key (checked in order).
OPENAI_COMPATIBLE_PROVIDERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "openai": (DEFAULT_OPENAI_URL, ("AGENTFORGE_API_KEY", "OPENAI_API_KEY")),
    "groq": ("https://api.groq.com/openai/v1", ("AGENTFORGE_API_KEY", "GROQ_API_KEY")),
}

KNOWN_PROVIDERS = ("ollama", *OPENAI_COMPATIBLE_PROVIDERS, "fake")

DEFAULT_BASE_URLS = {
    "ollama": DEFAULT_OLLAMA_URL,
    **{name: url for name, (url, _) in OPENAI_COMPATIBLE_PROVIDERS.items()},
}


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings."""

    provider: str = "ollama"
    model: str = "llama3.1"
    base_url: str = ""
    api_key: str | None = None
    temperature: float = 0.2
    max_tokens: int = 1024
    max_steps: int = 8
    timeout_s: float = 60.0
    trace_path: str | None = None
    workspace_root: str = "."
    system_prompt: str | None = None

    def resolved_base_url(self) -> str:
        return (self.base_url or DEFAULT_BASE_URLS.get(self.provider, "")).rstrip("/")

    def as_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if redact_secrets and data.get("api_key"):
            data["api_key"] = "***set***"
        return data


_FIELD_NAMES = {f.name for f in fields(Settings)}


def _coerce(key: str, value: Any) -> Any:
    if value is None:
        return None
    try:
        if key in ("temperature",):
            return float(value)
        if key in ("max_tokens", "max_steps"):
            return int(value)
        if key in ("timeout_s",):
            return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Setting {key!r} must be numeric, got {value!r}") from exc
    if key in (
        "trace_path",
        "system_prompt",
        "api_key",
        "base_url",
        "provider",
        "model",
        "workspace_root",
    ):
        return None if value is None else str(value)
    return value


def _read_config_file(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot read config file {path}: {exc}") from exc
    try:
        if path.suffix == ".toml":
            data = tomllib.loads(text)
        elif path.suffix == ".json":
            data = json.loads(text)
        else:
            raise ConfigError(f"Unsupported config format {path.suffix!r}; use .toml or .json")
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Invalid config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a table/object at the top level")
    # Allow a nested [agentforge] table for projects that share one config file.
    nested = data.get("agentforge")
    if isinstance(nested, dict):
        data = nested
    unknown = sorted(set(data) - _FIELD_NAMES)
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in {path}: {', '.join(unknown)}. "
            f"Known keys: {', '.join(sorted(_FIELD_NAMES))}"
        )
    return data


def discover_config_file(cwd: str | Path | None = None) -> Path | None:
    """Look for a config file in ``cwd`` (and stop; no parent traversal)."""
    root = Path(cwd or Path.cwd())
    for name in CONFIG_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _env_values(env: Mapping[str, str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for field_name in _FIELD_NAMES:
        raw = env.get(f"{ENV_PREFIX}{field_name.upper()}")
        if raw is not None and raw != "":
            values[field_name] = _coerce(field_name, raw)
    return values


def api_key_for(settings: Settings) -> str:
    """Resolve the API key for an OpenAI-compatible provider.

    ``AGENTFORGE_API_KEY`` (already merged into ``settings.api_key``) wins, then
    the provider's own conventional variable, e.g. ``GROQ_API_KEY``.
    """
    if settings.api_key:
        return settings.api_key
    _, env_names = OPENAI_COMPATIBLE_PROVIDERS.get(settings.provider, ("", ()))
    for name in env_names:
        value = os.environ.get(name)
        if value:
            return value
    return ""


def validate(settings: Settings) -> Settings:
    """Normalise and check settings; raises :class:`ConfigError` when invalid."""
    provider = settings.provider.strip().lower()
    if provider not in KNOWN_PROVIDERS:
        raise ConfigError(
            f"Unknown provider {settings.provider!r}. Choose one of: {', '.join(KNOWN_PROVIDERS)}"
        )
    if not settings.model.strip():
        raise ConfigError("model must not be empty")
    if not 0.0 <= settings.temperature <= 2.0:
        raise ConfigError(f"temperature must be between 0 and 2, got {settings.temperature}")
    if settings.max_tokens < 1:
        raise ConfigError(f"max_tokens must be >= 1, got {settings.max_tokens}")
    if settings.max_steps < 1:
        raise ConfigError(f"max_steps must be >= 1, got {settings.max_steps}")
    if settings.timeout_s <= 0:
        raise ConfigError(f"timeout_s must be > 0, got {settings.timeout_s}")
    if provider in OPENAI_COMPATIBLE_PROVIDERS:
        _, env_names = OPENAI_COMPATIBLE_PROVIDERS[provider]
        if not api_key_for(replace(settings, provider=provider)):
            raise ConfigError(
                f"The {provider} provider needs an API key: set "
                f"AGENTFORGE_API_KEY or {' or '.join(env_names[1:])}"
            )
    return replace(settings, provider=provider, model=settings.model.strip())


def load_settings(
    *,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> Settings:
    """Build :class:`Settings` from a config file, environment and overrides."""
    environment = os.environ if env is None else env
    values: dict[str, Any] = {}

    config_path = Path(path) if path is not None else discover_config_file(cwd)
    if path is not None and not Path(path).is_file():
        raise ConfigError(f"Config file not found: {path}")
    if config_path is not None:
        for key, value in _read_config_file(config_path).items():
            values[key] = _coerce(key, value)

    values.update(_env_values(environment))

    for key, value in (overrides or {}).items():
        if key not in _FIELD_NAMES:
            raise ConfigError(f"Unknown override {key!r}")
        if value is not None:
            values[key] = _coerce(key, value)

    return validate(Settings(**values))


def build_provider(settings: Settings) -> Provider:
    """Instantiate the provider described by ``settings``."""
    base_url = settings.resolved_base_url()
    if settings.provider == "ollama":
        return OllamaProvider(model=settings.model, base_url=base_url, timeout_s=settings.timeout_s)
    if settings.provider in OPENAI_COMPATIBLE_PROVIDERS:
        return OpenAICompatProvider(
            model=settings.model,
            base_url=base_url,
            api_key=api_key_for(settings),
            timeout_s=settings.timeout_s,
            name=settings.provider,
        )
    if settings.provider == "fake":
        return EchoProvider(model=settings.model)
    raise ConfigError(
        f"Cannot build provider {settings.provider!r}. Choose one of: {', '.join(KNOWN_PROVIDERS)}"
    )
