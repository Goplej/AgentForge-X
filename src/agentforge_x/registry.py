"""Tool registry: JSON-schema generation, argument validation, safe execution.

A tool is just a Python function with type hints and a docstring::

    registry = ToolRegistry()

    @registry.tool()
    def add(a: int, b: int) -> int:
        "Add two integers."
        return a + b

The registry derives the JSON schema the model needs from the hints, validates
and coerces the model's arguments, and converts *any* exception into an error
result that is fed back to the model instead of crashing the run.
"""

from __future__ import annotations

import inspect
import json
import logging
import types
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import ToolError, ToolNotFoundError
from .types import ToolResult

logger = logging.getLogger(__name__)

_JSON_SCALARS: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

DEFAULT_MAX_RESULT_CHARS = 8000


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool: its public schema plus the callable behind it."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def to_openai(self) -> dict[str, Any]:
        """Tool definition in the OpenAI / Ollama ``tools`` wire format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    # Ollama and OpenAI share the same shape; keep an explicit alias so call
    # sites read naturally and diverge safely if the APIs ever drift.
    to_ollama = to_openai


def _json_type(annotation: Any) -> tuple[str, bool]:
    """Map a Python annotation to ``(json_type, nullable)``."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return "string", False

    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) != len(args)
        if not non_none:
            return "null", True
        inner, _ = _json_type(non_none[0])
        return inner, nullable

    if origin is typing.Literal:
        return "string", False  # values are listed in the schema by the caller
    if origin in (list, tuple, set, frozenset, Sequence):
        return "array", False
    if origin in (dict, Mapping):
        return "object", False

    if annotation in _JSON_SCALARS:
        return _JSON_SCALARS[annotation], False

    # Unknown/complex annotation: advertise a string and let the tool coerce.
    return "string", False


def _summary(docstring: str | None, *, fallback: str) -> str:
    if not docstring:
        return fallback
    paragraph: list[str] = []
    for line in inspect.cleandoc(docstring).splitlines():
        stripped = line.strip()
        if not stripped:
            if paragraph:
                break
            continue
        if stripped.lower().startswith(("args:", "arguments:", "returns:", "raises:")):
            break
        paragraph.append(stripped)
    return " ".join(paragraph) or fallback


def infer_parameters(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build a JSON-schema ``object`` for a function's parameters."""
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # pragma: no cover - resolved lazily for exotic annotations
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(name, param.annotation)
        json_type, nullable = _json_type(annotation)

        entry: dict[str, Any] = {"type": json_type}
        origin = typing.get_origin(annotation)
        if origin is typing.Literal:
            entry["enum"] = list(typing.get_args(annotation))
        if nullable:
            entry["type"] = [json_type, "null"] if json_type != "null" else "null"
        properties[name] = entry

        if param.default is inspect.Parameter.empty and not nullable:
            required.append(name)

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _coerce(value: Any, annotation: Any, *, tool: str, arg: str) -> Any:
    """Best-effort coercion of model-supplied values (models love strings)."""
    if value is None:
        return None
    target = annotation
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(options) == 1:
            target = options[0]

    try:
        if target is int and not isinstance(value, bool):
            if isinstance(value, str):
                return int(value.strip())
            if isinstance(value, float) and value.is_integer():
                return int(value)
        elif target is float:
            return float(value)
        elif target is bool and isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "yes", "1"):
                return True
            if lowered in ("false", "no", "0"):
                return False
            raise ValueError(f"cannot read {value!r} as a boolean")
        elif target in (list, tuple, set) and isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, list):
                raise ValueError("expected a JSON array")
            return parsed
        elif target is dict and isinstance(value, str):
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError("expected a JSON object")
            return parsed
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{tool}: argument {arg!r} has the wrong type: {exc}") from exc
    return value


def _stringify(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str, sort_keys=True)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return str(result)


@dataclass
class ToolRegistry:
    """An ordered name -> :class:`ToolSpec` mapping."""

    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    _tools: dict[str, ToolSpec] = field(default_factory=dict, repr=False)

    # -- registration ------------------------------------------------------
    def register(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Any:
        """Register ``fn``. Works bare (``register(f)``) or as a decorator."""

        def _register(func: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or func.__name__
            if not tool_name.isidentifier():
                raise ToolError(f"Invalid tool name {tool_name!r}: must be a Python identifier")
            if tool_name in self._tools:
                raise ToolError(f"Tool {tool_name!r} is already registered")
            spec = ToolSpec(
                name=tool_name,
                description=description or _summary(func.__doc__, fallback=tool_name),
                parameters=parameters or infer_parameters(func),
                fn=func,
            )
            self._tools[tool_name] = spec
            return func

        return _register(fn) if fn is not None else _register

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Any:
        """Alias for :meth:`register`, for readable decorator use."""
        return self.register(fn, name=name, description=description, parameters=parameters)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # -- lookup ------------------------------------------------------------
    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(name, self.names()) from None

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools.values())

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[ToolSpec]:
        return iter(self._tools.values())

    # -- execution ---------------------------------------------------------
    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> ToolResult:
        """Execute a tool and always return a result (never raise for tool bugs)."""
        call_id = ""
        args = dict(arguments or {})
        try:
            spec = self.get(name)
        except ToolNotFoundError as exc:
            return ToolResult(call_id=call_id, name=name, content=str(exc), is_error=True)

        try:
            prepared, notes = self._prepare_arguments(spec, args)
            output = spec.fn(**prepared)
            content = _stringify(output)
            if notes:
                content = f"{content}\n[note: {notes}]"
            return ToolResult(call_id=call_id, name=name, content=self._truncate(content))
        except ToolError as exc:
            return ToolResult(call_id=call_id, name=name, content=str(exc), is_error=True)
        except Exception as exc:  # noqa: BLE001 - tool bugs must not kill the run
            logger.exception("Tool %s raised an unexpected error", name)
            msg = f"{name} failed: {type(exc).__name__}: {exc}"
            return ToolResult(call_id=call_id, name=name, content=msg, is_error=True)

    def _prepare_arguments(
        self, spec: ToolSpec, args: Mapping[str, Any]
    ) -> tuple[dict[str, Any], str]:
        signature = inspect.signature(spec.fn)
        try:
            hints = typing.get_type_hints(spec.fn)
        except Exception:  # pragma: no cover - exotic annotations
            hints = {}

        accepted = {
            p.name
            for p in signature.parameters.values()
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        }
        unknown = sorted(set(args) - accepted)
        prepared: dict[str, Any] = {}
        for key, value in args.items():
            if key not in accepted:
                continue
            prepared[key] = _coerce(value, hints.get(key, signature.parameters[key].annotation),
                                    tool=spec.name, arg=key)

        required = [
            p.name
            for p in signature.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
        missing = [name for name in required if name not in prepared]
        if missing:
            raise ToolError(
                f"{spec.name}: missing required argument(s): {', '.join(missing)}"
            )

        notes = f"ignored unknown argument(s): {', '.join(unknown)}" if unknown else ""
        return prepared, notes

    def _truncate(self, content: str) -> str:
        if len(content) <= self.max_result_chars:
            return content
        removed = len(content) - self.max_result_chars
        return (
            content[: self.max_result_chars]
            + f"\n... [truncated {removed} characters of tool output]"
        )

    # -- introspection -----------------------------------------------------
    def describe(self) -> str:
        """Human-readable summary, used by ``agentforge-x tools``."""
        if not self._tools:
            return "No tools registered."
        width = max(len(name) for name in self._tools)
        lines = []
        for spec in self._tools.values():
            required = spec.parameters.get("required", [])
            signature = ", ".join(
                f"{param}{'*' if param in required else ''}"
                for param in spec.parameters.get("properties", {})
            )
            lines.append(f"  {spec.name.ljust(width)}  {spec.description}")
            lines.append(f"  {' ' * width}  ({spec.name}({signature}))")
        return "\n".join(lines)
