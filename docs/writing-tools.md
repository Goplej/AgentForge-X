# Writing tools

A tool is a Python function with type hints and a docstring. Everything the
model needs — name, description, JSON schema — is derived from those.

```python
from agentforge_x import ToolRegistry

registry = ToolRegistry()

@registry.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount between two currencies.

    Args:
        amount: How much to convert.
        from_currency: ISO 4217 code, e.g. "EUR".
        to_currency: ISO 4217 code, e.g. "UAH".
    """
    rate = lookup_rate(from_currency, to_currency)
    return round(amount * rate, 2)
```

The model receives:

```json
{
  "type": "function",
  "function": {
    "name": "convert_currency",
    "description": "Convert an amount between two currencies.",
    "parameters": {
      "type": "object",
      "properties": {
        "amount": {"type": "number"},
        "from_currency": {"type": "string"},
        "to_currency": {"type": "string"}
      },
      "required": ["amount", "from_currency", "to_currency"]
    }
  }
}
```

## Rules the registry enforces

| Input | Behaviour |
| --- | --- |
| Parameter with a default | Optional in the schema |
| `str \| None` | Type `["string", "null"]`, optional |
| `Literal["a", "b"]` | `enum: ["a", "b"]` |
| `*args` / `**kwargs` | Omitted from the schema |
| Unknown argument from the model | Dropped, with a note appended to the result |
| Missing required argument | `ToolResult(is_error=True, "...missing required argument(s)...")` |
| `"42"` where `int` is expected | Coerced to `42`; uncoercible values become an error result |
| Any exception inside the tool | Error result containing the exception type and message |
| Result longer than `max_result_chars` | Truncated with an explicit marker |

## Return values

- `str` is passed through unchanged.
- Anything JSON-serialisable is serialised (`dict`, `list`, `int`, dataclasses
  via `default=str`).
- Prefer compact results. The output goes straight into the model's context, and
  large blobs cost tokens and attention.

## Safety checklist

When a tool can touch the outside world:

1. **Confine paths.** Use `agentforge_x.tools.resolve_within(root, path)`;
   it rejects `..`, absolute paths outside the root, and symlink escapes.
2. **Bound the work.** Cap bytes read, entries listed, iterations, or time spent.
   The built-in `read_text_file` refuses to read more than 1 MiB at all.
3. **Never `eval`.** `calculator` uses an AST whitelist for this reason; code
   execution via `__import__`, attribute access, comprehensions or lambdas is
   rejected before anything runs.
4. **Never trust the model's arguments.** The registry validates and coerces,
   but each tool must still validate domain rules (ranges, formats, permissions).
5. **Keep secrets out of results.** Anything a tool returns may end up in a trace,
   a log, or a third-party API.

## Testing tools offline

`ToolRegistry.call` never raises for tool bugs, so tests are plain assertions:

```python
def test_rejects_traversal(tmp_path):
    registry = make_builtin_registry(tmp_path)
    result = registry.call("read_text_file", {"path": "../../etc/passwd"})
    assert result.is_error
    assert "escapes the workspace root" in result.content
```

To test how the *agent* uses a tool, script the conversation:

```python
from agentforge_x import Agent, ScriptedProvider

provider = ScriptedProvider.tool_then_final("convert_currency",
                                            {"amount": 10, "from_currency": "EUR",
                                             "to_currency": "UAH"},
                                            "That is 440 UAH.")
result = Agent(provider=provider, tools=registry).run("10 EUR in UAH?")
assert result.tool_results[0].content == "440.0"
```
