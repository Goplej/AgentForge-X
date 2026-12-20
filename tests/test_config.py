"""Configuration: precedence, file formats, validation, provider wiring."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentforge_x.config import discover_config_file, load_settings
from agentforge_x.errors import ConfigError
from agentforge_x.providers import EchoProvider, OllamaProvider, OpenAICompatProvider


class DefaultsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        settings = load_settings(env={}, cwd=Path(tempfile.gettempdir()) / "no-such-dir")
        self.assertEqual(settings.provider, "ollama")
        self.assertEqual(settings.model, "llama3.1")
        self.assertEqual(settings.max_steps, 8)
        self.assertEqual(settings.temperature, 0.2)
        self.assertEqual(settings.resolved_base_url(), "http://localhost:11434")

    def test_openai_default_base_url(self) -> None:
        settings = load_settings(
            env={},
            cwd=Path(tempfile.gettempdir()),
            overrides={"provider": "openai", "api_key": "k"},
        )
        self.assertEqual(settings.resolved_base_url(), "https://api.openai.com/v1")

    def test_explicit_base_url_is_used_and_stripped(self) -> None:
        settings = load_settings(
            env={}, cwd=Path(tempfile.gettempdir()), overrides={"base_url": "http://host:1234/v1/"}
        )
        self.assertEqual(settings.resolved_base_url(), "http://host:1234/v1")


class EnvironmentTests(unittest.TestCase):
    def test_env_overrides_defaults(self) -> None:
        settings = load_settings(env={"AGENTFORGE_MODEL": "qwen3", "AGENTFORGE_MAX_STEPS": "3"})
        self.assertEqual(settings.model, "qwen3")
        self.assertEqual(settings.max_steps, 3)

    def test_empty_env_value_is_ignored(self) -> None:
        settings = load_settings(env={"AGENTFORGE_MODEL": ""})
        self.assertEqual(settings.model, "llama3.1")

    def test_non_numeric_env_value_is_a_config_error(self) -> None:
        with self.assertRaises(ConfigError) as ctx:
            load_settings(env={"AGENTFORGE_MAX_STEPS": "many"})
        self.assertIn("max_steps", str(ctx.exception))

    def test_overrides_beat_env(self) -> None:
        settings = load_settings(
            env={"AGENTFORGE_MODEL": "from-env"}, overrides={"model": "from-override"}
        )
        self.assertEqual(settings.model, "from-override")

    def test_unknown_override_is_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            load_settings(env={}, overrides={"mdel": "typo"})


class FileTests(unittest.TestCase):
    def test_toml_file_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text('provider = "fake"\nmodel = "tiny"\ntemperature = 0.9\n')
            settings = load_settings(path=path, env={})
            self.assertEqual(settings.provider, "fake")
            self.assertEqual(settings.model, "tiny")
            self.assertEqual(settings.temperature, 0.9)

    def test_json_file_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text('{"model": "json-model", "max_tokens": 64}')
            settings = load_settings(path=path, env={})
            self.assertEqual(settings.model, "json-model")
            self.assertEqual(settings.max_tokens, 64)

    def test_nested_agentforge_table_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text('[agentforge]\nmodel = "nested"\n')
            settings = load_settings(path=path, env={})
            self.assertEqual(settings.model, "nested")

    def test_env_beats_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text('model = "from-file"\n')
            settings = load_settings(path=path, env={"AGENTFORGE_MODEL": "from-env"})
            self.assertEqual(settings.model, "from-env")

    def test_config_is_discovered_in_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".agentforge.toml").write_text('model = "discovered"\n')
            self.assertEqual(discover_config_file(tmp).name, ".agentforge.toml")
            self.assertEqual(load_settings(env={}, cwd=tmp).model, "discovered")

    def test_no_config_file_is_fine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(discover_config_file(tmp))
            self.assertEqual(load_settings(env={}, cwd=tmp).model, "llama3.1")

    def test_missing_explicit_path_is_an_error(self) -> None:
        with self.assertRaises(ConfigError) as ctx:
            load_settings(path="/nonexistent/agentforge.toml", env={})
        self.assertIn("not found", str(ctx.exception))

    def test_unknown_key_in_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text('modle = "typo"\n')
            with self.assertRaises(ConfigError) as ctx:
                load_settings(path=path, env={})
            self.assertIn("modle", str(ctx.exception))

    def test_invalid_toml_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.toml"
            path.write_text("this is [not toml")
            with self.assertRaises(ConfigError) as ctx:
                load_settings(path=path, env={})
            self.assertIn("Invalid config file", str(ctx.exception))

    def test_unsupported_suffix_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.yaml"
            path.write_text("model: x")
            with self.assertRaises(ConfigError):
                load_settings(path=path, env={})


class ValidationTests(unittest.TestCase):
    def test_unknown_provider(self) -> None:
        with self.assertRaises(ConfigError) as ctx:
            load_settings(env={}, overrides={"provider": "gpt5"})
        self.assertIn("Unknown provider", str(ctx.exception))

    def test_provider_is_lowercased(self) -> None:
        self.assertEqual(load_settings(env={}, overrides={"provider": "FAKE"}).provider, "fake")

    def test_temperature_bounds(self) -> None:
        with self.assertRaises(ConfigError):
            load_settings(env={}, overrides={"temperature": 3.0})

    def test_max_tokens_must_be_positive(self) -> None:
        with self.assertRaises(ConfigError):
            load_settings(env={}, overrides={"max_tokens": 0})

    def test_max_steps_must_be_positive(self) -> None:
        with self.assertRaises(ConfigError):
            load_settings(env={}, overrides={"max_steps": 0})

    def test_timeout_must_be_positive(self) -> None:
        with self.assertRaises(ConfigError):
            load_settings(env={}, overrides={"timeout_s": 0})

    def test_openai_requires_api_key(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(ConfigError) as ctx:
            load_settings(env={}, overrides={"provider": "openai"})
        self.assertIn("API key", str(ctx.exception))

    def test_groq_requires_api_key(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(ConfigError) as ctx:
            load_settings(env={}, overrides={"provider": "groq"})
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_openai_accepts_agentforge_api_key(self) -> None:
        settings = load_settings(
            env={"AGENTFORGE_API_KEY": "sk-test"}, overrides={"provider": "openai"}
        )
        self.assertEqual(settings.api_key, "sk-test")

    def test_api_key_is_redacted_in_dict(self) -> None:
        settings = load_settings(env={}, overrides={"api_key": "sk-secret"})
        self.assertEqual(settings.as_dict()["api_key"], "***set***")
        self.assertEqual(settings.as_dict(redact_secrets=False)["api_key"], "sk-secret")


class ProviderWiringTests(unittest.TestCase):
    def test_builds_ollama(self) -> None:
        from agentforge_x.config import build_provider

        provider = build_provider(load_settings(env={}))
        self.assertIsInstance(provider, OllamaProvider)
        self.assertEqual(provider.model, "llama3.1")

    def test_builds_openai_compatible(self) -> None:
        from agentforge_x.config import build_provider

        settings = load_settings(env={}, overrides={"provider": "openai", "api_key": "sk-1"})
        provider = build_provider(settings)
        self.assertIsInstance(provider, OpenAICompatProvider)
        self.assertEqual(provider.client.headers["Authorization"], "Bearer sk-1")

    def test_builds_groq_preset(self) -> None:
        from agentforge_x.config import build_provider

        settings = load_settings(env={}, overrides={"provider": "groq", "api_key": "gsk-1"})
        self.assertEqual(settings.resolved_base_url(), "https://api.groq.com/openai/v1")
        provider = build_provider(settings)
        self.assertIsInstance(provider, OpenAICompatProvider)
        self.assertEqual(provider.name, "groq")
        self.assertEqual(provider.client.headers["Authorization"], "Bearer gsk-1")

    def test_groq_reads_its_conventional_env_var(self) -> None:
        from agentforge_x.config import build_provider

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk-env"}, clear=True):
            settings = load_settings(env={}, overrides={"provider": "groq"})
            provider = build_provider(settings)
        self.assertEqual(provider.client.headers["Authorization"], "Bearer gsk-env")

    def test_builds_fake(self) -> None:
        from agentforge_x.config import build_provider

        provider = build_provider(load_settings(env={}, overrides={"provider": "fake"}))
        self.assertIsInstance(provider, EchoProvider)


if __name__ == "__main__":
    unittest.main()
