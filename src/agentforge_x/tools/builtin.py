"""Built-in tools: arithmetic, time, and sandboxed file access.

Two of these exist mostly to demonstrate the *safe* way to expose capability to
a model:

* :func:`calculator` evaluates an AST whitelist, so ``__import__('os')`` or
  attribute access in an expression is rejected instead of executed.
* :func:`read_text_file` / :func:`list_directory` resolve every path against a
  workspace root and refuse anything that escapes it, including via ``..`` or
  symlinks.

The sandbox root is bound per registry (a closure), not stored in module state,
so two agents with different roots in the same process cannot interfere.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..errors import ToolError
from ..registry import ToolRegistry

MAX_EXPRESSION_LENGTH = 256
MAX_POW_EXPONENT = 64
MAX_RESULT_ABS = 1e100
MAX_LISTING_ENTRIES = 200
MAX_READ_BYTES = 1 << 20  # 1 MiB hard ceiling regardless of caller input

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError("Only numeric literals are allowed in expressions")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        handler = _BIN_OPS.get(type(node.op))
        if handler is None:
            raise ToolError(f"Operator {type(node.op).__name__} is not allowed")
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW_EXPONENT:
            raise ToolError(f"Exponent is limited to +/-{MAX_POW_EXPONENT}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolError("Division by zero")
        try:
            return handler(left, right)
        except OverflowError as exc:
            raise ToolError(f"Result is too large: {exc}") from exc
    if isinstance(node, ast.UnaryOp):
        handler = _UNARY_OPS.get(type(node.op))
        if handler is None:
            raise ToolError(f"Unary operator {type(node.unaryop).__name__} is not allowed")
        return handler(_eval_node(node.operand))
    raise ToolError(
        f"Unsupported expression element: {type(node).__name__}. "
        "Only numbers and + - * / // % ** are allowed."
    )


def calculator(expression: str) -> float:
    """Evaluate a basic arithmetic expression, e.g. "(2 + 3) * 4 ** 2".

    Args:
        expression: Arithmetic using numbers, parentheses and + - * / // % **.
    """
    if not isinstance(expression, str):
        raise ToolError("expression must be a string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError(f"Expression is too long (max {MAX_EXPRESSION_LENGTH} characters)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Invalid expression: {exc.msg}") from exc
    result = _eval_node(tree)
    if abs(result) > MAX_RESULT_ABS:
        raise ToolError("Result is too large")
    return result


def current_time(offset_hours: float = 0.0) -> str:
    """Return the current UTC time, optionally shifted by whole hours.

    Args:
        offset_hours: Hours to add to UTC, e.g. 2 for CEST, -5 for EST.
    """
    if not -24 <= offset_hours <= 24:
        raise ToolError("offset_hours must be between -24 and 24")
    tz = timezone(timedelta(hours=offset_hours))
    now = datetime.now(tz)
    return now.strftime("%Y-%m-%dT%H:%M:%S%z") + f" (UTC{offset_hours:+g})"


def resolve_within(root: str | Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` and guarantee it stays inside ``root``."""
    root_path = Path(root).expanduser().resolve()
    target = root_path / str(candidate)
    try:
        resolved = target.expanduser().resolve(strict=False)
    except OSError as exc:  # pragma: no cover - unusual filesystems
        raise ToolError(f"Cannot resolve path {candidate!r}: {exc}") from exc
    try:
        resolved.relative_to(root_path)
    except ValueError:
        raise ToolError(
            f"Path {candidate!r} escapes the workspace root {root_path}; access denied"
        ) from None
    return resolved


def read_text_file(path: str, *, root: str | Path = ".", max_bytes: int = 65536) -> str:
    """Read a UTF-8 text file from the workspace.

    Args:
        path: Path relative to the workspace root.
        root: Sandbox root (bound by ``make_builtin_registry``).
        max_bytes: Maximum number of bytes to read (default 64 KiB).
    """
    if max_bytes < 1 or max_bytes > MAX_READ_BYTES:
        raise ToolError(f"max_bytes must be between 1 and {MAX_READ_BYTES}")
    target = resolve_within(root, path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if not target.is_file():
        raise ToolError(f"Not a regular file: {path}")
    with target.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    truncated = len(data) > max_bytes
    text = data[:max_bytes].decode("utf-8", errors="replace")
    if truncated:
        text += f"\n... [truncated at {max_bytes} bytes]"
    return text


def list_directory(path: str = ".", *, root: str | Path = ".") -> list[str]:
    """List entries of a directory inside the workspace.

    Args:
        path: Directory relative to the workspace root (default ".").
        root: Sandbox root (bound by ``make_builtin_registry``).
    """
    target = resolve_within(root, path)
    if not target.exists():
        raise ToolError(f"Directory not found: {path}")
    if not target.is_dir():
        raise ToolError(f"Not a directory: {path}")
    entries: list[str] = []
    for child in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        entries.append(f"{child.name}/" if child.is_dir() else child.name)
        if len(entries) >= MAX_LISTING_ENTRIES:
            entries.append(f"... [listing truncated at {MAX_LISTING_ENTRIES} entries]")
            break
    return entries


def make_builtin_registry(workspace_root: str | Path = ".") -> ToolRegistry:
    """Return a registry with the built-in tools sandboxed to ``workspace_root``."""
    root = Path(workspace_root).expanduser().resolve()
    registry = ToolRegistry()

    registry.register(
        calculator,
        description="Evaluate basic arithmetic (+ - * / // % ** and parentheses).",
    )
    registry.register(
        current_time,
        description="Get the current time in ISO 8601, optionally offset from UTC by hours.",
    )

    def _read_file(path: str, max_bytes: int = 65536) -> str:
        return read_text_file(path, root=root, max_bytes=max_bytes)

    def _list_dir(path: str = ".") -> list[str]:
        return list_directory(path, root=root)

    registry.register(
        _read_file,
        name="read_text_file",
        description=f"Read a UTF-8 text file under {root} (path relative to that root).",
    )
    registry.register(
        _list_dir,
        name="list_directory",
        description=f"List a directory under {root} (path relative to that root).",
    )
    return registry
