"""Built-in tools, with emphasis on the sandbox and the safe evaluator."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import agentforge_x.tools.builtin as builtin_impl
from agentforge_x.errors import ToolError
from agentforge_x.tools import (
    calculator,
    current_time,
    list_directory,
    make_builtin_registry,
    read_text_file,
    resolve_within,
)


class CalculatorTests(unittest.TestCase):
    def test_basic_arithmetic(self) -> None:
        self.assertEqual(calculator("2 + 3 * 4"), 14.0)
        self.assertEqual(calculator("(2 + 3) * 4 ** 2"), 80.0)
        self.assertEqual(calculator("7 // 2"), 3.0)
        self.assertEqual(calculator("7 % 4"), 3.0)
        self.assertEqual(calculator("-3 + +2"), -1.0)
        self.assertEqual(calculator("1.5 * 2"), 3.0)

    def test_rejects_code_execution(self) -> None:
        for expression in (
            "__import__('os').system('echo pwned')",
            "open('/etc/passwd').read()",
            "(1).__class__",
            "[x for x in range(3)]",
            "lambda: 1",
            "a + 1",
            "True + 1",
            "'a' * 3",
        ):
            with self.subTest(expression=expression), self.assertRaises(ToolError):
                calculator(expression)

    def test_rejects_division_by_zero(self) -> None:
        with self.assertRaises(ToolError):
            calculator("1 / 0")

    def test_rejects_huge_exponent(self) -> None:
        with self.assertRaises(ToolError):
            calculator("9 ** 100")

    def test_rejects_long_expressions(self) -> None:
        with self.assertRaises(ToolError):
            calculator("1 + " * 200 + "1")

    def test_rejects_syntax_errors(self) -> None:
        with self.assertRaises(ToolError):
            calculator("2 +")


class CurrentTimeTests(unittest.TestCase):
    def test_returns_iso_string(self) -> None:
        value = current_time(0)
        self.assertIn("UTC+0", value)
        self.assertRegex(value, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")

    def test_offset(self) -> None:
        self.assertIn("UTC+2", current_time(2))
        self.assertIn("UTC-5", current_time(-5))

    def test_offset_bounds(self) -> None:
        with self.assertRaises(ToolError):
            current_time(100)


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        (self.root / "notes.txt").write_text("hello sandbox", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "inner.txt").write_text("inner", encoding="utf-8")

    def test_reads_file_inside_root(self) -> None:
        self.assertEqual(read_text_file("notes.txt", root=self.root), "hello sandbox")

    def test_reads_nested_file(self) -> None:
        self.assertEqual(read_text_file("sub/inner.txt", root=self.root), "inner")

    def test_blocks_parent_traversal(self) -> None:
        with self.assertRaises(ToolError) as ctx:
            read_text_file("../outside.txt", root=self.root)
        self.assertIn("escapes the workspace root", str(ctx.exception))

    def test_blocks_absolute_path_outside_root(self) -> None:
        with self.assertRaises(ToolError):
            read_text_file("/etc/passwd", root=self.root)

    def test_blocks_symlink_escape(self) -> None:
        link = self.root / "link.txt"
        target = Path(self.tmp.name).parent / "agentforge-outside.txt"
        target.write_text("secret", encoding="utf-8")
        self.addCleanup(lambda: target.unlink(missing_ok=True))
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):  # pragma: no cover - platform dependent
            self.skipTest("symlinks not supported here")
        with self.assertRaises(ToolError):
            read_text_file("link.txt", root=self.root)

    def test_missing_file(self) -> None:
        with self.assertRaises(ToolError) as ctx:
            read_text_file("nope.txt", root=self.root)
        self.assertIn("File not found", str(ctx.exception))

    def test_directory_is_not_a_file(self) -> None:
        with self.assertRaises(ToolError):
            read_text_file("sub", root=self.root)

    def test_truncation_at_max_bytes(self) -> None:
        text = read_text_file("notes.txt", root=self.root, max_bytes=4)
        self.assertTrue(text.startswith("hell"))
        self.assertIn("truncated at 4 bytes", text)

    def test_max_bytes_bounds(self) -> None:
        with self.assertRaises(ToolError):
            read_text_file("notes.txt", root=self.root, max_bytes=0)
        with self.assertRaises(ToolError):
            read_text_file("notes.txt", root=self.root, max_bytes=10**9)

    def test_listing_directories_first(self) -> None:
        entries = list_directory(".", root=self.root)
        self.assertEqual(entries[0], "sub/")
        self.assertIn("notes.txt", entries)

    def test_listing_limit(self) -> None:
        for index in range(5):
            (self.root / f"f{index}.txt").write_text("x", encoding="utf-8")
        original = builtin_impl.MAX_LISTING_ENTRIES
        builtin_impl.MAX_LISTING_ENTRIES = 3
        self.addCleanup(setattr, builtin_impl, "MAX_LISTING_ENTRIES", original)
        entries = list_directory(".", root=self.root)
        self.assertIn("... [listing truncated at 3 entries]", entries)
        self.assertEqual(len(entries), 4)

    def test_listing_missing_directory(self) -> None:
        with self.assertRaises(ToolError):
            list_directory("nope", root=self.root)

    def test_resolve_within_returns_paths_inside(self) -> None:
        resolved = resolve_within(self.root, "sub/inner.txt")
        self.assertTrue(str(resolved).startswith(str(self.root)))


class BuiltinRegistryTests(unittest.TestCase):
    def test_registry_exposes_all_tools(self) -> None:
        registry = make_builtin_registry(".")
        self.assertEqual(
            set(registry.names()),
            {"calculator", "current_time", "read_text_file", "list_directory"},
        )

    def test_registry_is_sandboxed_to_its_own_root(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            Path(first, "only-first.txt").write_text("1", encoding="utf-8")
            Path(second, "only-second.txt").write_text("2", encoding="utf-8")
            reg_first = make_builtin_registry(first)
            reg_second = make_builtin_registry(second)

            self.assertFalse(reg_first.call("read_text_file", {"path": "only-first.txt"}).is_error)
            blocked = reg_second.call("read_text_file", {"path": "only-first.txt"})
            self.assertTrue(blocked.is_error)
            self.assertIn("File not found", blocked.content)

    def test_registry_rejects_traversal_from_model(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            registry = make_builtin_registry(root)
            result = registry.call("read_text_file", {"path": "../../etc/passwd"})
            self.assertTrue(result.is_error)
            self.assertIn("escapes", result.content)

    def test_registry_calculator_roundtrip(self) -> None:
        result = make_builtin_registry(".").call("calculator", {"expression": "6*7"})
        self.assertFalse(result.is_error)
        self.assertEqual(result.content, "42.0")


if __name__ == "__main__":
    unittest.main()
