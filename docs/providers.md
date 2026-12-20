# Providers

A provider translates AgentForge-X messages into a wire format and the reply
back into a `Completion`. It contains no agent policy: no loops, no retries of
tool calls, no prompt construction.

## The interface

```python
class Provider(Protocol):
    name: str

    def complete(self, messages, tools=(), *, temperature=0.2, max_tokens=1024) -> Completion: ...
    def health_check(self) -> tuple[bool, str]: ...
```

`messages` is a sequence of `Message`; `tools` is a sequence of `ToolSpec`.
Return a `Completion(message=..., usage=..., raw=...)`. Usage keys follow the
OpenAI naming (`prompt_tokens`, `completion_tokens`, `total_tokens`) so the CLI
and traces do not need provider-specific branches.

## Built-in providers

| Name | Endpoint | Key required | Notes |
| --- | --- | --- | --- |
| `ollama` | `POST /api/chat` | No | Tool calls arrive as objects; tool results are sent back with `tool_name`. |
| `openai` | `POST /chat/completions` | Yes | Works with vLLM, LM Studio, OpenRouter, Groq — set `base_url`. |
| `fake` | none | No | Deterministic echo, for demos and CI. |

### Ollama specifics

- `options.temperature` and `options.num_predict` map to AgentForge's
  `temperature` and `max_tokens`.
- Tool calling requires a model that supports it. If `doctor` reports the model
  is not installed, run `ollama pull <model>`.
- Usage is read from `prompt_eval_count` / `eval_count`.

### OpenAI-compatible specifics

- Tool arguments arrive as a JSON **string**; they are parsed and validated, and
  malformed JSON raises `ProviderError` rather than silently becoming `{}`.
- Set `base_url` to `http://localhost:1234/v1` (LM Studio) or your vLLM endpoint.
- Some servers ignore `tool_choice`; AgentForge-X never sets it, so behaviour is
  portable.

## Writing a provider

```python
from agentforge_x import Completion, Message
from agentforge_x.providers import HttpJsonClient
from agentforge_x.registry import ToolSpec
from agentforge_x.types import ToolCall


class MyProvider:
    name = "my-llm"

    def __init__(self, model: str, base_url: str, api_key: str = "") -> None:
        self.model = model
        self.client = HttpJsonClient(
            base_url=base_url,
            provider=self.name,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def complete(self, messages, tools=(), *, temperature=0.2, max_tokens=1024):
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [spec.to_openai() for spec in tools]

        data = self.client.post("/v1/complete", payload)
        message = Message(role="assistant", content=data["text"])
        return Completion(message=message, raw=data, model=self.model)

    def health_check(self):
        try:
            self.client.get("/v1/health")
        except Exception as exc:
            return False, str(exc)
        return True, "reachable"
```

Then register it in `config.build_provider` (one `if` branch) and add the name to
`KNOWN_PROVIDERS`. Both are covered by tests in `tests/test_config.py`.

Rules of thumb:

- Reuse `HttpJsonClient` so retry/backoff behaviour stays uniform.
- Raise `ProviderError` for anything the caller cannot fix; let `ConfigError`
  handle missing keys and bad URLs before a request is made.
- Never log raw credentials — traces already redact known key names.
