"""Structured run tracing.

Every agent run can be recorded as JSON Lines: one event per line, easy to
``jq``, easy to diff, and safe to keep because credential-looking keys are
redacted before anything is written.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

_REDACT_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "token",
    "access_token",
    "refresh_token",
    "password",
    "secret",
    "client_secret",
}
_REDACTED = "***redacted***"


def redact(value: Any) -> Any:
    """Recursively replace credential-looking values."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower().replace("-", "_")
            out[key] = _REDACTED if lowered in _REDACT_KEYS else redact(item)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value


class Tracer(Protocol):
    """Anything that can record run events."""

    def event(self, kind: str, **payload: Any) -> None: ...

    def close(self) -> None: ...


class NullTracer:
    """Default no-op tracer."""

    def event(self, kind: str, **payload: Any) -> None:  # noqa: ARG002
        return None

    def close(self) -> None:
        return None


class JsonlTracer:
    """Append-only JSON Lines trace writer."""

    def __init__(self, path: str | Path, *, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False

    def event(self, kind: str, **payload: Any) -> None:
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "event": kind,
            **redact(payload),
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            if self._closed:
                return
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def read_events(self) -> list[dict[str, Any]]:
        """Convenience for tests and the CLI."""
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
