"""Tool registry: schema inference, validation, coercion, failure handling."""

from __future__ import annotations

import unittest
from typing import Literal

from agentforge_x.errors import ToolError
from agentforge_x.registry import ToolRegistry, infer_parameters


class SchemaInferenceTests(unittest.TestCase):
    def test_infers_types_and_required(self) -> None:
        def sample(name: str, count: int = 3, ratio: float = 0.5, flag: bool = False) -> str:
            "A sample tool."
            return "ok"

        schema = infer_parameters(sample)
        props = schema["properties"]
        self.assertEqual(props["name"]["type"], "string")
        self.assertEqual(props["count"]["type"], "integer")
        self.assertEqual(props["ratio"]["type"], "number")
        self.assertEqual(props["flag"]["type"], "boolean")
        self.assertEqual(schema["required"], ["name"])

    def test_optional_parameter_is_not_required(self) -> None:
        def sample(text: str | None = None) -> str:
            return text or ""

        schema = infer_parameters(sample)
        self.assertEqual(schema["properties"]["text"]["type"], ["string", "null"])
        self.assertNotIn("required", schema)

    def test_var_args_are_skipped(self) -> None:
        def sample(a: int, *args: str, **kwargs: str) -> int:
            return a

        props = infer_parameters(sample)["properties"]
        self.assertEqual(list(props), ["a"])

    def test_literal_becomes_enum(self) -> None:
        def sample(mode: Literal["fast", "safe"]) -> str:
            return mode

        self.assertEqual(infer_parameters(sample)["properties"]["mode"]["enum"], ["fast", "safe"])

    def test_description_comes_from_first_docstring_paragraph(self) -> None:
        registry = ToolRegistry()

        @registry.tool()
        def sample(a: int) -> int:
            """Double the number.

            Args:
                a: the value.
            """
            return a * 2

        self.assertEqual(registry.get("sample").description, "Double the number.")

    def test_openai_schema_shape(self) -> None:
        registry = ToolRegistry()
        registry.register(lambda a: a, name="noop", description="No-op.")
        encoded = registry.get("noop").to_openai()
        self.assertEqual(encoded["type"], "function")
        self.assertEqual(encoded["function"]["name"], "noop")
        self.assertEqual(encoded["function"]["parameters"]["type"], "object")


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = ToolRegistry()

        @self.registry.tool()
        def add(a: int, b: int) -> int:
            "Add two integers."
            return a + b

        @self.registry.tool()
        def boom() -> None:
            "Always fails."
            raise RuntimeError("kaboom")

    def test_bare_decorator_works(self) -> None:
        registry = ToolRegistry()

        @registry.tool
        def hello() -> str:
            "Say hi."
            return "hi"

        self.assertIn("hello", registry)

    def test_call_success(self) -> None:
        result = self.registry.call("add", {"a": 2, "b": 3})
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "5")

    def test_call_coerces_string_numbers(self) -> None:
        result = self.registry.call("add", {"a": "20", "b": "22"})
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "42")

    def test_call_rejects_uncoercible_values(self) -> None:
        result = self.registry.call("add", {"a": "twenty", "b": 1})
        self.assertTrue(result.is_error)
        self.assertIn("wrong type", result.content)

    def test_missing_required_argument(self) -> None:
        result = self.registry.call("add", {"a": 1})
        self.assertTrue(result.is_error)
        self.assertIn("missing required argument", result.content)

    def test_unknown_arguments_are_dropped_with_a_note(self) -> None:
        result = self.registry.call("add", {"a": 1, "b": 2, "turbo": True})
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "3\n[note: ignored unknown argument(s): turbo]")

    def test_tool_exception_becomes_error_result(self) -> None:
        result = self.registry.call("boom", {})
        self.assertTrue(result.is_error)
        self.assertIn("RuntimeError", result.content)
        self.assertIn("kaboom", result.content)

    def test_unknown_tool_lists_available_names(self) -> None:
        result = self.registry.call("nope", {})
        self.assertTrue(result.is_error)
        self.assertIn("Unknown tool 'nope'", result.content)
        self.assertIn("add", result.content)

    def test_non_string_results_are_json(self) -> None:
        registry = ToolRegistry()

        @registry.tool()
        def data() -> dict:
            "Return a mapping."
            return {"b": 2, "a": 1}

        self.assertEqual(registry.call("data", {}).content, '{"a": 1, "b": 2}')

    def test_results_are_truncated(self) -> None:
        registry = ToolRegistry(max_result_chars=10)

        @registry.tool()
        def long_text() -> str:
            "Return a long string."
            return "x" * 50

        content = registry.call("long_text", {}).content
        self.assertTrue(content.startswith("x" * 10))
        self.assertIn("truncated 40 characters", content)

    def test_duplicate_registration_is_rejected(self) -> None:
        with self.assertRaises(ToolError):
            self.registry.register(lambda: None, name="add")

    def test_invalid_name_is_rejected(self) -> None:
        with self.assertRaises(ToolError):
            self.registry.register(lambda: None, name="not a name")

    def test_len_and_iteration(self) -> None:
        self.assertEqual(len(self.registry), 2)
        self.assertEqual([spec.name for spec in self.registry], ["add", "boom"])

    def test_unregister(self) -> None:
        self.registry.unregister("boom")
        self.assertNotIn("boom", self.registry)

    def test_describe_is_human_readable(self) -> None:
        text = self.registry.describe()
        self.assertIn("add", text)
        self.assertIn("Add two integers.", text)
        self.assertIn("add(a*, b*)", text)

    def test_empty_describe(self) -> None:
        self.assertEqual(ToolRegistry().describe(), "No tools registered.")

    def test_custom_parameters_override_schema(self) -> None:
        registry = ToolRegistry()
        registry.register(
            lambda mode: mode,
            name="mode",
            description="Pick a mode.",
            parameters={
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["a", "b"]}},
                "required": ["mode"],
            },
        )
        self.assertEqual(registry.get("mode").parameters["properties"]["mode"]["enum"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
