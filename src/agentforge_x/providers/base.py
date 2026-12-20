"""Provider interface and the small JSON-over-HTTP client they share."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..errors import ProviderError
from ..registry import ToolSpec
from ..types import Completion, Message

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
BODY_SNIPPET = 500


@runtime_checkable
class Provider(Protocol):
    """A chat-completion backend that may request tool calls."""

    name: str

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Completion:
        """Return the next assistant message."""
        ...

    def health_check(self) -> tuple[bool, str]:
        """Return ``(ok, detail)`` for ``agentforge-x doctor``."""
        ...


@dataclass
class HttpJsonClient:
    """Minimal JSON HTTP client with bounded retries.

    Deliberately built on ``urllib`` so the core has zero runtime dependency.
    Retries cover transport errors and the retryable status set; 4xx responses
    other than 408/409/425/429 fail immediately, because retrying a bad request
    only wastes the caller's quota.
    """

    base_url: str
    provider: str = ""
    timeout_s: float = 60.0
    retries: int = 2
    backoff_s: float = 0.5
    headers: dict[str, str] = field(default_factory=dict)
    sleep = staticmethod(time.sleep)  # injectable for tests

    def _url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        return self._request("POST", self._url(path), body)

    def get(self, path: str) -> dict[str, Any]:
        return self._request("GET", self._url(path), None)

    def _request(self, method: str, url: str, body: bytes | None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self.headers)
        last_error: ProviderError | None = None

        for attempt in range(self.retries + 1):
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    raw = response.read().decode("utf-8", errors="replace")
                return self._parse(raw, url)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:BODY_SNIPPET]
                last_error = ProviderError(
                    f"{method} {url} failed with HTTP {exc.code}: {detail}",
                    provider=self.provider,
                    status_code=exc.code,
                    body=detail,
                )
                if exc.code not in RETRY_STATUS:
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                reason = getattr(exc, "reason", exc)
                last_error = ProviderError(
                    f"{method} {url} failed: {reason}. Is the provider running and reachable?",
                    provider=self.provider,
                )
            if attempt < self.retries:
                self.sleep(self.backoff_s * (2**attempt))

        assert last_error is not None  # loop always sets it before falling through
        raise last_error

    def _parse(self, raw: str, url: str) -> dict[str, Any]:
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"{url} returned invalid JSON: {exc}. Body starts: {raw[:BODY_SNIPPET]!r}",
                provider=self.provider,
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError(
                f"{url} returned {type(data).__name__}, expected a JSON object",
                provider=self.provider,
            )
        if isinstance(data.get("error"), (str, dict)):
            message = data["error"] if isinstance(data["error"], str) else json.dumps(data["error"])
            raise ProviderError(
                f"{self.provider or 'provider'} reported an error: {message}",
                provider=self.provider,
            )
        return data


def parse_tool_arguments(raw: Any, *, provider: str) -> dict[str, Any]:
    """Accept dict or JSON-string arguments and normalise to a dict."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"{provider} returned unparseable tool arguments: {exc}. Raw: {raw[:200]!r}",
                provider=provider,
            ) from exc
        if not isinstance(parsed, dict):
            raise ProviderError(
                f"{provider} returned tool arguments of type "
                f"{type(parsed).__name__}, expected an object",
                provider=provider,
            )
        return parsed
    raise ProviderError(
        f"{provider} returned tool arguments of type {type(raw).__name__}", provider=provider
    )
