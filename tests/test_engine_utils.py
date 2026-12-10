import unittest
from unittest.mock import MagicMock, patch

from engine.utils import parse_openai_request_content


class TestParseOpenAIRequestContent(unittest.TestCase):
    FALLBACK_MAX_TOKENS = 2048

    def setUp(self):
        self.log = MagicMock()
        logger_patch = patch(
            "engine.utils.logger.get_logger",
            return_value=self.log,
        )
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

    def _parse(self, fields=None, fallback_max_tokens=None):
        request_data = {
            "messages": [{"role": "user", "content": "Hello"}],
        }
        if fields is not None:
            request_data.update(fields)
        if fallback_max_tokens is None:
            fallback_max_tokens = self.FALLBACK_MAX_TOKENS

        return parse_openai_request_content(
            request_data,
            fallback_max_tokens=fallback_max_tokens,
        )

    def _assert_fallback_warning(self, expected_limit):
        self.log.warning.assert_called_once()
        call = self.log.warning.call_args
        message = str(call.args[0])
        if len(call.args) > 1:
            message = message % call.args[1:]

        self.assertIn(str(expected_limit), message)

    def test_max_tokens_is_used_without_warning(self):
        result = self._parse({"max_tokens": 512})

        self.assertEqual(result, ("messages", "Hello", 512, 1))
        self.log.warning.assert_not_called()

    def test_max_completion_tokens_is_used_without_warning(self):
        result = self._parse({"max_completion_tokens": 1024})

        self.assertEqual(result, ("messages", "Hello", 1024, 1))
        self.log.warning.assert_not_called()

    def test_max_tokens_takes_priority_over_max_completion_tokens(self):
        result = self._parse(
            {"max_tokens": 512, "max_completion_tokens": 1024}
        )

        self.assertEqual(result[2], 512)
        self.log.warning.assert_not_called()

    def test_null_max_tokens_uses_max_completion_tokens(self):
        result = self._parse(
            {"max_tokens": None, "max_completion_tokens": 1024}
        )

        self.assertEqual(result[2], 1024)
        self.log.warning.assert_not_called()

    def test_null_max_completion_tokens_does_not_override_max_tokens(self):
        result = self._parse(
            {"max_tokens": 512, "max_completion_tokens": None}
        )

        self.assertEqual(result[2], 512)
        self.log.warning.assert_not_called()

    def test_missing_limits_use_configured_fallback_and_warn(self):
        result = self._parse()

        self.assertEqual(
            result,
            ("messages", "Hello", self.FALLBACK_MAX_TOKENS, 1),
        )
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    def test_null_limits_use_configured_fallback_and_warn(self):
        for fields in (
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
        ):
            with self.subTest(fields=fields):
                self.log.reset_mock()

                result = self._parse(fields)

                self.assertEqual(result[2], self.FALLBACK_MAX_TOKENS)
                self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    def test_fallback_uses_supplied_value_instead_of_hardcoded_limit(self):
        for fallback in (1, 512, 4096, 8192, 16384):
            with self.subTest(fallback=fallback):
                self.log.reset_mock()

                result = self._parse(fallback_max_tokens=fallback)

                self.assertEqual(result[2], fallback)
                self._assert_fallback_warning(fallback)

    def test_explicit_limit_equal_to_fallback_does_not_warn(self):
        for field in ("max_tokens", "max_completion_tokens"):
            with self.subTest(field=field):
                self.log.reset_mock()

                result = self._parse({field: self.FALLBACK_MAX_TOKENS})

                self.assertEqual(result[2], self.FALLBACK_MAX_TOKENS)
                self.log.warning.assert_not_called()

    def test_zero_max_tokens_does_not_trigger_fallback(self):
        result = self._parse(
            {"max_tokens": 0, "max_completion_tokens": 1024}
        )

        self.assertEqual(result[2], 0)
        self.log.warning.assert_not_called()

    def test_zero_max_completion_tokens_does_not_trigger_fallback(self):
        result = self._parse(
            {"max_tokens": None, "max_completion_tokens": 0}
        )

        self.assertEqual(result[2], 0)
        self.log.warning.assert_not_called()

    def test_fallback_warning_is_emitted_for_each_use(self):
        self._parse(fallback_max_tokens=512)
        self._parse(fallback_max_tokens=8192)

        self.assertEqual(self.log.warning.call_count, 2)
        for call, expected_limit in zip(
            self.log.warning.call_args_list,
            (512, 8192),
        ):
            message = str(call.args[0])
            if len(call.args) > 1:
                message = message % call.args[1:]
            self.assertIn(str(expected_limit), message)

    def test_fallback_preserves_prompt_and_message_count(self):
        result = self._parse(
            {
                "messages": [
                    {"role": "system", "content": "Be helpful."},
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi"},
                ],
            },
            fallback_max_tokens=8192,
        )

        self.assertEqual(
            result,
            ("messages", "Be helpful.HelloHi", 8192, 3),
        )
        self._assert_fallback_warning(8192)

    def test_parsing_does_not_add_fallback_to_request(self):
        request_data = {
            "messages": [{"role": "user", "content": "Hello"}],
        }

        parse_openai_request_content(
            request_data,
            fallback_max_tokens=self.FALLBACK_MAX_TOKENS,
        )

        self.assertEqual(
            request_data,
            {"messages": [{"role": "user", "content": "Hello"}]},
        )


if __name__ == "__main__":
    unittest.main()
