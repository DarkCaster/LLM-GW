import tempfile
import unittest
from pathlib import Path

from config.config import ConfigLoader


class ConfigurationTestCase(unittest.TestCase):
    def setUp(self):
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary_directory.cleanup)
        self._config_path = Path(self._temporary_directory.name) / "test.cfg.lua"

    def _load_config(
        self,
        server_fields="",
        model_fields="",
        first_variant_fields="",
        second_variant_fields="",
    ):
        # Binary paths need not exist: these tests only load configuration.
        script = """
server = {
    listen_v4 = "127.0.0.1:7777",
    listen_v6 = "none",
    health_check_timeout = 5,
    engine_startup_timeout = 60,
    engine_idle_timeout = 120,
    %s
}

example_model = {
    engine = presets.engines.llamacpp,
    name = "test-model",
    connect = "http://127.0.0.1:8080",
    %s
    variants = {
        {
            binary = "/unused/llama-server",
            args = {},
            context = 4096,
            %s
        },
        {
            binary = "/unused/llama-server",
            args = {},
            context = 8192,
            %s
        },
    },
}

models = { example_model }
""" % (
            server_fields,
            model_fields,
            first_variant_fields,
            second_variant_fields,
        )
        self._config_path.write_text(script, encoding="utf-8")
        return ConfigLoader(str(self._config_path)).cfg


class TestFallbackMaxTokensConfiguration(ConfigurationTestCase):
    def _assert_fallback_values(self, cfg, server, model, first, second):
        expected = {
            "server.fallback_max_tokens": server,
            "models.1.fallback_max_tokens": model,
            "models.1.variants.1.fallback_max_tokens": first,
            "models.1.variants.2.fallback_max_tokens": second,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(cfg.get_type(key), "number")
                self.assertEqual(cfg.get_int(key), value)

    def test_missing_setting_defaults_to_4096_at_all_levels(self):
        cfg = self._load_config()

        self._assert_fallback_values(cfg, 4096, 4096, 4096, 4096)

    def test_server_value_is_inherited_by_model_and_variants(self):
        cfg = self._load_config(server_fields="fallback_max_tokens = 2048,")

        self._assert_fallback_values(cfg, 2048, 2048, 2048, 2048)

    def test_model_override_is_inherited_by_variants(self):
        cfg = self._load_config(
            server_fields="fallback_max_tokens = 2048,",
            model_fields="fallback_max_tokens = 8192,",
        )

        self._assert_fallback_values(cfg, 2048, 8192, 8192, 8192)

    def test_variant_override_does_not_change_parent_or_sibling(self):
        cfg = self._load_config(
            server_fields="fallback_max_tokens = 2048,",
            model_fields="fallback_max_tokens = 8192,",
            first_variant_fields="fallback_max_tokens = 1024,",
        )

        self._assert_fallback_values(cfg, 2048, 8192, 1024, 8192)

    def test_variants_can_have_independent_overrides(self):
        cfg = self._load_config(
            server_fields="fallback_max_tokens = 2048,",
            model_fields="fallback_max_tokens = 8192,",
            first_variant_fields="fallback_max_tokens = 1024,",
            second_variant_fields="fallback_max_tokens = 16384,",
        )

        self._assert_fallback_values(cfg, 2048, 8192, 1024, 16384)

    def test_model_override_works_with_default_server_value(self):
        cfg = self._load_config(model_fields="fallback_max_tokens = 1024,")

        self._assert_fallback_values(cfg, 4096, 1024, 1024, 1024)

    def test_variant_override_works_with_default_parent_values(self):
        cfg = self._load_config(first_variant_fields="fallback_max_tokens = 512,")

        self._assert_fallback_values(cfg, 4096, 4096, 512, 4096)

    def test_one_is_a_valid_fallback(self):
        cfg = self._load_config(server_fields="fallback_max_tokens = 1,")

        self._assert_fallback_values(cfg, 1, 1, 1, 1)

    def test_explicit_nil_uses_default_or_inherited_value(self):
        cfg = self._load_config(
            server_fields="fallback_max_tokens = nil,",
            model_fields="fallback_max_tokens = nil,",
            first_variant_fields="fallback_max_tokens = nil,",
        )

        self._assert_fallback_values(cfg, 4096, 4096, 4096, 4096)

    def test_invalid_fallback_values_are_rejected_at_each_level(self):
        invalid_values = (
            "0",
            "-1",
            "1.5",
            '"2048"',
            '"invalid"',
            "true",
            "false",
            "{}",
        )
        scopes = (
            "server_fields",
            "model_fields",
            "first_variant_fields",
            "second_variant_fields",
        )

        for scope in scopes:
            for value in invalid_values:
                with self.subTest(scope=scope, value=value):
                    fields = {
                        "server_fields": "fallback_max_tokens = 2048,",
                        "model_fields": "fallback_max_tokens = 4096,",
                    }
                    fields[scope] = f"fallback_max_tokens = {value},"

                    with self.assertRaises(Exception):
                        self._load_config(**fields)


class TestDefaultImageTokensConfiguration(ConfigurationTestCase):
    def _assert_image_values(self, cfg, server, model, first, second):
        expected = {
            "server.default_image_tokens": server,
            "models.1.default_image_tokens": model,
            "models.1.variants.1.default_image_tokens": first,
            "models.1.variants.2.default_image_tokens": second,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(cfg.get_type(key), "number")
                self.assertEqual(cfg.get_int(key), value)

    def test_missing_setting_defaults_to_2048_at_all_levels(self):
        cfg = self._load_config()

        self._assert_image_values(cfg, 2048, 2048, 2048, 2048)

    def test_server_value_is_inherited_by_model_and_variants(self):
        cfg = self._load_config(server_fields="default_image_tokens = 1024,")

        self._assert_image_values(cfg, 1024, 1024, 1024, 1024)

    def test_model_override_is_inherited_by_variants(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
        )

        self._assert_image_values(cfg, 1024, 4096, 4096, 4096)

    def test_variant_override_does_not_change_parent_or_sibling(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
            first_variant_fields="default_image_tokens = 512,",
        )

        self._assert_image_values(cfg, 1024, 4096, 512, 4096)

    def test_second_variant_override_does_not_change_parent_or_sibling(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
            second_variant_fields="default_image_tokens = 8192,",
        )

        self._assert_image_values(cfg, 1024, 4096, 4096, 8192)

    def test_variants_can_have_independent_overrides(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
            first_variant_fields="default_image_tokens = 512,",
            second_variant_fields="default_image_tokens = 8192,",
        )

        self._assert_image_values(cfg, 1024, 4096, 512, 8192)

    def test_model_override_works_with_default_server_value(self):
        cfg = self._load_config(model_fields="default_image_tokens = 4096,")

        self._assert_image_values(cfg, 2048, 4096, 4096, 4096)

    def test_variant_override_works_with_default_parent_values(self):
        cfg = self._load_config(first_variant_fields="default_image_tokens = 512,")

        self._assert_image_values(cfg, 2048, 2048, 512, 2048)

    def test_one_is_valid_at_each_level(self):
        for scope, expected in (
            ("server_fields", (1, 1, 1, 1)),
            ("model_fields", (2048, 1, 1, 1)),
            ("first_variant_fields", (2048, 2048, 1, 2048)),
            ("second_variant_fields", (2048, 2048, 2048, 1)),
        ):
            with self.subTest(scope=scope):
                cfg = self._load_config(
                    **{scope: "default_image_tokens = 1,"}
                )

                self._assert_image_values(cfg, *expected)

    def test_explicit_nil_uses_default_value(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = nil,",
            model_fields="default_image_tokens = nil,",
            first_variant_fields="default_image_tokens = nil,",
            second_variant_fields="default_image_tokens = nil,",
        )

        self._assert_image_values(cfg, 2048, 2048, 2048, 2048)

    def test_explicit_nil_inherits_server_value(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = nil,",
            first_variant_fields="default_image_tokens = nil,",
            second_variant_fields="default_image_tokens = nil,",
        )

        self._assert_image_values(cfg, 1024, 1024, 1024, 1024)

    def test_explicit_nil_variants_inherit_model_override(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
            first_variant_fields="default_image_tokens = nil,",
            second_variant_fields="default_image_tokens = nil,",
        )

        self._assert_image_values(cfg, 1024, 4096, 4096, 4096)

    def test_invalid_values_are_rejected_at_each_level(self):
        invalid_values = (
            "0",
            "-1",
            "1.5",
            '"2048"',
            '"invalid"',
            "true",
            "false",
            "{}",
            "math.huge",
            "-math.huge",
            "(0/0)",
        )
        scopes = (
            "server_fields",
            "model_fields",
            "first_variant_fields",
            "second_variant_fields",
        )

        for scope in scopes:
            for value in invalid_values:
                with self.subTest(scope=scope, value=value):
                    fields = {
                        "server_fields": "default_image_tokens = 1024,",
                        "model_fields": "default_image_tokens = 4096,",
                        "first_variant_fields": "default_image_tokens = 512,",
                        "second_variant_fields": "default_image_tokens = 8192,",
                    }
                    fields[scope] = f"default_image_tokens = {value},"

                    with self.assertRaises(Exception):
                        self._load_config(**fields)

    def test_image_allowances_do_not_change_response_fallback_defaults(self):
        cfg = self._load_config(
            server_fields="default_image_tokens = 1024,",
            model_fields="default_image_tokens = 4096,",
            first_variant_fields="default_image_tokens = 512,",
            second_variant_fields="default_image_tokens = 8192,",
        )

        self._assert_image_values(cfg, 1024, 4096, 512, 8192)
        for key in (
            "server.fallback_max_tokens",
            "models.1.fallback_max_tokens",
            "models.1.variants.1.fallback_max_tokens",
            "models.1.variants.2.fallback_max_tokens",
        ):
            with self.subTest(key=key):
                self.assertEqual(cfg.get_int(key), 4096)

    def test_response_fallback_overrides_do_not_change_image_defaults(self):
        cfg = self._load_config(
            server_fields="fallback_max_tokens = 512,",
            model_fields="fallback_max_tokens = 1024,",
            first_variant_fields="fallback_max_tokens = 8192,",
            second_variant_fields="fallback_max_tokens = 16384,",
        )

        self._assert_image_values(cfg, 2048, 2048, 2048, 2048)

    def test_image_allowances_and_response_fallbacks_are_independent(self):
        cfg = self._load_config(
            server_fields=(
                "default_image_tokens = 1024, fallback_max_tokens = 512,"
            ),
            model_fields=(
                "default_image_tokens = 4096, fallback_max_tokens = 8192,"
            ),
            first_variant_fields=(
                "default_image_tokens = 256, fallback_max_tokens = 16384,"
            ),
            second_variant_fields="default_image_tokens = 8192,",
        )

        self._assert_image_values(cfg, 1024, 4096, 256, 8192)
        expected = {
            "server.fallback_max_tokens": 512,
            "models.1.fallback_max_tokens": 8192,
            "models.1.variants.1.fallback_max_tokens": 16384,
            "models.1.variants.2.fallback_max_tokens": 8192,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(cfg.get_int(key), value)


if __name__ == "__main__":
    unittest.main()
