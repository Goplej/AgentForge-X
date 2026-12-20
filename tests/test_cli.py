"""CLI smoke tests: exit codes, output, scaffolding and config handling."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from agentforge_x import __version__
from agentforge_x.cli import main


class CliTestCase(unittest.TestCase):
    """Run every CLI test inside an empty temp dir with a clean environment."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = Path(self.tmp.name)
        previous = os.getcwd()
        os.chdir(self.cwd)
        self.addCleanup(os.chdir, previous)

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTFORGE_")}
        patcher = mock.patch.dict(os.environ, clean_env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()


class VersionAndHelpTests(CliTestCase):
    def test_version_flag(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout), self.assertRaises(SystemExit) as ctx:
            main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(__version__, stdout.getvalue())

    def test_no_command_prints_help(self) -> None:
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("agentforge-x", out)
        self.assertIn("run", out)

    def test_unknown_command_exits_with_usage_error(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            main(["frobnicate"])
        self.assertEqual(ctx.exception.code, 2)

    def test_invalid_provider_choice_exits_with_usage_error(self) -> None:
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            main(["run", "hi", "--provider", "gpt5"])
        self.assertEqual(ctx.exception.code, 2)


class RunCommandTests(CliTestCase):
    def test_run_with_fake_provider(self) -> None:
        code, out, _ = self.run_cli("run", "hello world", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn("echo: hello world", out)

    def test_run_joins_prompt_words(self) -> None:
        code, out, _ = self.run_cli("run", "hello", "there", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn("echo: hello there", out)

    def test_run_json_output_is_machine_readable(self) -> None:
        code, out, _ = self.run_cli("run", "json please", "--provider", "fake", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["answer"], "echo: json please")
        self.assertEqual(payload["stop_reason"], "final")
        self.assertEqual(payload["steps"], 1)

    def test_run_writes_trace_file(self) -> None:
        trace = self.cwd / "traces" / "run.jsonl"
        code, _, _ = self.run_cli("run", "trace me", "--provider", "fake", "--trace", str(trace))
        self.assertEqual(code, 0)
        self.assertTrue(trace.exists())
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(events[0]["event"], "run_start")

    def test_empty_prompt_is_rejected(self) -> None:
        code, _, err = self.run_cli("run", "   ", "--provider", "fake")
        self.assertEqual(code, 2)
        self.assertIn("must not be empty", err)

    def test_config_error_returns_exit_code_two(self) -> None:
        (self.cwd / ".agentforge.toml").write_text('modle = "typo"\n')
        code, _, err = self.run_cli("run", "hi", "--provider", "fake")
        self.assertEqual(code, 2)
        self.assertIn("config error", err)


class ConfigIntegrationTests(CliTestCase):
    def test_trace_path_from_config_is_used(self) -> None:
        (self.cwd / ".agentforge.toml").write_text('trace_path = "traces/from-config.jsonl"\n')
        code, _, _ = self.run_cli("run", "traced by config", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertTrue((self.cwd / "traces" / "from-config.jsonl").exists())

    def test_workspace_root_from_config_is_used(self) -> None:
        (self.cwd / "sandbox").mkdir()
        (self.cwd / ".agentforge.toml").write_text('workspace_root = "sandbox"\n')
        code, out, _ = self.run_cli("doctor", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn(str((self.cwd / "sandbox").resolve()), out)

    def test_explicit_workspace_flag_wins_over_config(self) -> None:
        (self.cwd / "sandbox").mkdir()
        (self.cwd / "other").mkdir()
        (self.cwd / ".agentforge.toml").write_text('workspace_root = "sandbox"\n')
        code, out, _ = self.run_cli("doctor", "--provider", "fake", "--workspace", "other")
        self.assertEqual(code, 0)
        self.assertIn(str((self.cwd / "other").resolve()), out)


class ToolsCommandTests(CliTestCase):
    def test_lists_builtin_tools(self) -> None:
        code, out, _ = self.run_cli("tools")
        self.assertEqual(code, 0)
        for name in ("calculator", "current_time", "read_text_file", "list_directory"):
            self.assertIn(name, out)


class DoctorCommandTests(CliTestCase):
    def test_doctor_with_fake_provider_succeeds(self) -> None:
        code, out, _ = self.run_cli("doctor", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn("provider      fake -> OK", out)
        self.assertIn("offline echo provider", out)

    def test_doctor_never_prints_the_api_key(self) -> None:
        with mock.patch.dict(os.environ, {"AGENTFORGE_API_KEY": "sk-super-secret"}):
            code, out, _ = self.run_cli("doctor", "--provider", "fake", "--model", "x")
        self.assertEqual(code, 0)
        self.assertNotIn("sk-super-secret", out)
        self.assertIn("***set***", out)

    def test_doctor_reports_an_env_api_key_as_set(self) -> None:
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-super-secret"}):
            code, out, _ = self.run_cli(
                "doctor",
                "--provider",
                "groq",
                "--model",
                "m",
                "--base-url",
                "http://127.0.0.1:9",
            )
        self.assertEqual(code, 1)
        self.assertIn("***set*** (from environment)", out)
        self.assertNotIn("gsk-super-secret", out)

    def test_doctor_unreachable_provider_fails(self) -> None:
        code, out, _ = self.run_cli(
            "doctor", "--provider", "ollama", "--base-url", "http://127.0.0.1:9", "--model", "m"
        )
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out)


class InitCommandTests(CliTestCase):
    def test_init_writes_files(self) -> None:
        code, out, _ = self.run_cli("init")
        self.assertEqual(code, 0)
        self.assertTrue((self.cwd / ".agentforge.toml").exists())
        self.assertTrue((self.cwd / ".env.example").exists())
        self.assertIn("wrote", out)

    def test_init_does_not_overwrite_by_default(self) -> None:
        (self.cwd / ".agentforge.toml").write_text("# mine\n")
        code, out, _ = self.run_cli("init")
        self.assertEqual(code, 0)
        self.assertIn("skip", out)
        self.assertEqual((self.cwd / ".agentforge.toml").read_text(), "# mine\n")

    def test_init_force_overwrites(self) -> None:
        (self.cwd / ".agentforge.toml").write_text("# mine\n")
        code, _, _ = self.run_cli("init", "--force")
        self.assertEqual(code, 0)
        self.assertIn("provider", (self.cwd / ".agentforge.toml").read_text())

    def test_init_then_run_uses_generated_config(self) -> None:
        self.run_cli("init")
        code, out, _ = self.run_cli("run", "from config", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn("echo: from config", out)


class ChatCommandTests(CliTestCase):
    def test_chat_loop_and_exit(self) -> None:
        stdin = io.StringIO("hello\nexit\n")
        with mock.patch("sys.stdin", stdin):
            code, out, _ = self.run_cli("chat", "--provider", "fake")
        self.assertEqual(code, 0)
        self.assertIn("agent> echo: hello", out)

    def test_chat_handles_eof(self) -> None:
        with mock.patch("sys.stdin", io.StringIO("")):
            code, _, _ = self.run_cli("chat", "--provider", "fake")
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
