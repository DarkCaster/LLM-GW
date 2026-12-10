import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from engine.llamacpp_standalone_tokenizer import LlamaStandaloneTokenizer


class TestLlamaStandaloneTokenizerTokenEstimation(unittest.IsolatedAsyncioTestCase):
    BINARY_PATH = "/unused/llama-tokenize"
    ARGS = ["--log-disable", "--stdin", "--ids", "-m", "/unused/model.gguf"]
    FALLBACK_MAX_TOKENS = 2048
    EXTRA_TOKENS_PER_MESSAGE = 8
    EXTRA_TOKENS = 16

    def setUp(self):
        self.log = MagicMock()
        logger_patch = patch(
            "engine.standalone_tokenizer.logger.get_logger",
            return_value=self.log,
        )
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

        self.process = MagicMock()
        self.process.returncode = 0
        self.process.communicate = AsyncMock(
            return_value=(b"[10, 20, 30]", b"")
        )

        subprocess_patch = patch(
            "engine.llamacpp_standalone_tokenizer.asyncio.subprocess."
            "create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=self.process,
        )
        self.spawn = subprocess_patch.start()
        self.addCleanup(subprocess_patch.stop)

        self.tokenizer = self._make_tokenizer(self.FALLBACK_MAX_TOKENS)

    def _make_tokenizer(self, fallback_max_tokens):
        return LlamaStandaloneTokenizer(
            add_tokens_per_message=self.EXTRA_TOKENS_PER_MESSAGE,
            add_tokens=self.EXTRA_TOKENS,
            binary_path=self.BINARY_PATH,
            args=self.ARGS,
            fallback_max_tokens=fallback_max_tokens,
        )

    def _request(self, **fields):
        request_data = {
            "messages": [{"role": "user", "content": "Hello"}],
        }
        request_data.update(fields)
        return request_data

    def _expected_total(self, response_limit, token_count=3, message_count=1):
        return (
            token_count
            + response_limit
            + message_count * self.EXTRA_TOKENS_PER_MESSAGE
            + self.EXTRA_TOKENS
        )

    def _assert_fallback_warning(self, expected_limit):
        self.log.warning.assert_called_once()
        call = self.log.warning.call_args
        message = str(call.args[0])
        if len(call.args) > 1:
            message = message % call.args[1:]
        self.assertIn(str(expected_limit), message)

    async def test_missing_limits_add_configured_fallback_and_overhead(self):
        result = await self.tokenizer.estimate_tokens(self._request())

        self.assertEqual(
            result,
            self._expected_total(self.FALLBACK_MAX_TOKENS),
        )
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_null_limits_use_configured_fallback(self):
        for fields in (
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
        ):
            with self.subTest(fields=fields):
                self.log.reset_mock()

                result = await self.tokenizer.estimate_tokens(
                    self._request(**fields)
                )

                self.assertEqual(
                    result,
                    self._expected_total(self.FALLBACK_MAX_TOKENS),
                )
                self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_different_configured_fallback_values_affect_total(self):
        for fallback in (1, 512, 4096, 8192):
            with self.subTest(fallback=fallback):
                self.log.reset_mock()
                tokenizer = self._make_tokenizer(fallback)

                result = await tokenizer.estimate_tokens(self._request())

                self.assertEqual(result, self._expected_total(fallback))
                self._assert_fallback_warning(fallback)

    async def test_explicit_limits_take_priority_without_warning(self):
        cases = (
            ({"max_tokens": 512}, 512),
            ({"max_completion_tokens": 1024}, 1024),
            ({"max_tokens": 512, "max_completion_tokens": 1024}, 512),
            ({"max_tokens": None, "max_completion_tokens": 1024}, 1024),
            ({"max_tokens": 512, "max_completion_tokens": None}, 512),
            ({"max_tokens": 0, "max_completion_tokens": 1024}, 0),
            ({"max_tokens": None, "max_completion_tokens": 0}, 0),
            (
                {"max_tokens": self.FALLBACK_MAX_TOKENS},
                self.FALLBACK_MAX_TOKENS,
            ),
        )

        for fields, expected_limit in cases:
            with self.subTest(fields=fields):
                self.log.reset_mock()

                result = await self.tokenizer.estimate_tokens(
                    self._request(**fields)
                )

                self.assertEqual(result, self._expected_total(expected_limit))
                self.log.warning.assert_not_called()

    async def test_counts_overhead_for_each_message(self):
        request_data = self._request(
            messages=[
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(
            result,
            self._expected_total(self.FALLBACK_MAX_TOKENS, message_count=3),
        )
        self.process.communicate.assert_awaited_once_with(
            input=b"Be helpful.HelloHi"
        )
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_passes_binary_arguments_and_prompt_to_subprocess(self):
        await self.tokenizer.estimate_tokens(
            self._request(max_tokens=512)
        )

        self.spawn.assert_awaited_once()
        self.assertEqual(
            self.spawn.call_args.args,
            (self.BINARY_PATH, *self.ARGS),
        )
        self.process.communicate.assert_awaited_once_with(input=b"Hello")

    async def test_sends_unicode_prompt_as_utf8(self):
        prompt = "Привет, мир!"

        await self.tokenizer.estimate_tokens(
            self._request(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
            )
        )

        self.process.communicate.assert_awaited_once_with(
            input=prompt.encode("utf-8")
        )

    async def test_estimation_does_not_insert_fallback_into_request(self):
        request_data = self._request()

        await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(
            request_data,
            {"messages": [{"role": "user", "content": "Hello"}]},
        )

    async def test_empty_token_array_still_adds_fallback_and_overhead(self):
        self.process.communicate.return_value = (b"[]", b"")

        result = await self.tokenizer.estimate_tokens(self._request())

        self.assertEqual(
            result,
            self._expected_total(self.FALLBACK_MAX_TOKENS, token_count=0),
        )
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_token_array_with_surrounding_output_is_parsed(self):
        self.process.communicate.return_value = (
            b"Tokenizer initialized\n[10, 20, 30]\nFinished\n",
            b"",
        )

        result = await self.tokenizer.estimate_tokens(self._request())

        self.assertEqual(
            result,
            self._expected_total(self.FALLBACK_MAX_TOKENS),
        )
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_invalid_output_returns_configured_fallback(self):
        for stdout in (
            b"",
            b"No token array",
            b"[10, 20",
            b"[invalid]",
        ):
            with self.subTest(stdout=stdout):
                self.log.reset_mock()
                self.process.communicate.return_value = (stdout, b"")

                result = await self.tokenizer.estimate_tokens(self._request())

                self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
                self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_subprocess_start_error_returns_configured_fallback(self):
        self.spawn.side_effect = OSError("Tokenizer executable unavailable")

        result = await self.tokenizer.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_communication_error_returns_configured_fallback(self):
        self.process.communicate.side_effect = OSError("Tokenizer pipe failed")

        result = await self.tokenizer.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_invalid_output_preserves_explicit_response_limit(self):
        self.process.communicate.return_value = (b"Invalid output", b"")

        result = await self.tokenizer.estimate_tokens(
            self._request(max_tokens=512)
        )

        self.assertEqual(result, 512)
        self.log.warning.assert_not_called()


if __name__ == "__main__":
    unittest.main()
