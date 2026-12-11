import copy
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from engine.llamacpp_standalone_tokenizer import LlamaStandaloneTokenizer


class TestLlamaStandaloneTokenizerTokenEstimation(unittest.IsolatedAsyncioTestCase):
    BINARY_PATH = "/unused/llama-tokenize"
    ARGS = ["--log-disable", "--stdin", "--ids", "-m", "/unused/model.gguf"]
    FALLBACK_MAX_TOKENS = 2048
    DEFAULT_IMAGE_TOKENS = 4096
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

    def _make_tokenizer(self, fallback_max_tokens, default_image_tokens=None):
        if default_image_tokens is None:
            default_image_tokens = self.DEFAULT_IMAGE_TOKENS
        return LlamaStandaloneTokenizer(
            add_tokens_per_message=self.EXTRA_TOKENS_PER_MESSAGE,
            add_tokens=self.EXTRA_TOKENS,
            binary_path=self.BINARY_PATH,
            args=self.ARGS,
            fallback_max_tokens=fallback_max_tokens,
            default_image_tokens=default_image_tokens,
        )

    def _request(self, **fields):
        request_data = {
            "messages": [{"role": "user", "content": "Hello"}],
        }
        request_data.update(fields)
        return request_data

    def _image(self, url="https://example.com/image.png", **fields):
        image_url = {"url": url}
        image_url.update(fields)
        return {"type": "image_url", "image_url": image_url}

    def _image_request(self, **fields):
        request_data = self._request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe these images."},
                        self._image(),
                        self._image("data:image/png;base64,aW1hZ2U="),
                    ],
                }
            ]
        )
        request_data.update(fields)
        return request_data

    def _expected_total(
        self,
        response_limit,
        token_count=3,
        message_count=1,
        image_count=0,
        default_image_tokens=None,
    ):
        if default_image_tokens is None:
            default_image_tokens = self.DEFAULT_IMAGE_TOKENS
        return (
            token_count
            + response_limit
            + message_count * self.EXTRA_TOKENS_PER_MESSAGE
            + self.EXTRA_TOKENS
            + image_count * default_image_tokens
        )

    def _assert_fallback_warning(self, expected_limit):
        self.log.warning.assert_called_once()
        call = self.log.warning.call_args
        message = str(call.args[0])
        if len(call.args) > 1:
            message = message % call.args[1:]
        self.assertIn(str(expected_limit), message)

    def _assert_image_estimation_log(self, image_count, image_tokens, total):
        messages = []
        for call in self.log.debug.call_args_list:
            message = str(call.args[0])
            if len(call.args) > 1:
                message = message % call.args[1:]
            messages.append(message)

        self.assertTrue(
            any(
                "Token estimation:" in message
                and f"image_count={image_count}," in message
                and f"image_tokens={image_tokens}," in message
                and f"total={total}" in message
                for message in messages
            ),
            f"Expected image estimation details, got: {messages!r}",
        )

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

    async def test_text_only_estimate_logs_zero_image_allowance(self):
        result = await self.tokenizer.estimate_tokens(
            self._request(max_tokens=128)
        )

        self.assertEqual(result, self._expected_total(128))
        self._assert_image_estimation_log(0, 0, result)
        self.log.warning.assert_not_called()

    async def test_remote_and_inline_images_add_fixed_allowances(self):
        result = await self.tokenizer.estimate_tokens(
            self._image_request(max_tokens=128)
        )

        image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(result, self._expected_total(128, image_count=2))
        self.process.communicate.assert_awaited_once_with(
            input=b"Describe these images."
        )
        self._assert_image_estimation_log(2, image_tokens, result)
        self.log.warning.assert_not_called()

    async def test_single_image_adds_one_allowance(self):
        request_data = self._request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        self._image(),
                    ],
                }
            ],
            max_tokens=128,
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(result, self._expected_total(128, image_count=1))
        self._assert_image_estimation_log(1, self.DEFAULT_IMAGE_TOKENS, result)

    async def test_image_only_message_adds_image_allowance(self):
        self.process.communicate.return_value = (b"[]", b"")
        request_data = self._request(
            messages=[{"role": "user", "content": [self._image()]}],
            max_tokens=128,
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        # Preserve the parser's existing text-item count: an image-only
        # message contributes no per-text-message overhead.
        self.assertEqual(
            result,
            self._expected_total(
                128, token_count=0, message_count=0, image_count=1
            ),
        )
        self.process.communicate.assert_awaited_once_with(input=b"")
        self._assert_image_estimation_log(1, self.DEFAULT_IMAGE_TOKENS, result)

    async def test_image_allowance_uses_configured_value(self):
        for allowance in (1, 512, 2048, 8192):
            with self.subTest(allowance=allowance):
                self.log.reset_mock()
                tokenizer = self._make_tokenizer(
                    self.FALLBACK_MAX_TOKENS,
                    default_image_tokens=allowance,
                )

                result = await tokenizer.estimate_tokens(
                    self._image_request(max_tokens=128)
                )

                self.assertEqual(
                    result,
                    self._expected_total(
                        128,
                        image_count=2,
                        default_image_tokens=allowance,
                    ),
                )
                self._assert_image_estimation_log(2, 2 * allowance, result)
                self.log.warning.assert_not_called()

    async def test_images_across_messages_and_repeated_urls_are_counted(self):
        request_data = self._request(
            messages=[
                {"role": "system", "content": "Be helpful."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe these."},
                        self._image(),
                        self._image(),
                    ],
                },
                {"role": "assistant", "content": "Another image?"},
                {
                    "role": "user",
                    "content": [
                        self._image("data:image/png;base64,aW1hZ2U="),
                        {"type": "text", "text": "Compare them."},
                    ],
                },
            ],
            max_tokens=128,
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        image_tokens = 3 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(
            result,
            self._expected_total(128, message_count=4, image_count=3),
        )
        self.process.communicate.assert_awaited_once_with(
            input=b"Be helpful.Describe these.Another image?Compare them."
        )
        self._assert_image_estimation_log(3, image_tokens, result)

    async def test_mixed_content_preserves_existing_text_item_overhead(self):
        request_data = self._request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe "},
                        self._image(),
                        {"type": "text", "text": "this image."},
                    ],
                }
            ],
            max_tokens=128,
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(
            result,
            self._expected_total(128, message_count=2, image_count=1),
        )
        self.process.communicate.assert_awaited_once_with(
            input=b"Describe this image."
        )

    async def test_image_detail_does_not_change_allowance(self):
        request_data = self._request(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare these images."},
                        self._image(detail="low"),
                        self._image(detail="high"),
                        self._image(detail="auto"),
                    ],
                }
            ],
            max_tokens=128,
        )

        result = await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(result, self._expected_total(128, image_count=3))
        self._assert_image_estimation_log(
            3, 3 * self.DEFAULT_IMAGE_TOKENS, result
        )

    async def test_image_allowance_is_independent_of_response_limit(self):
        cases = (
            ({}, self.FALLBACK_MAX_TOKENS, True),
            ({"max_tokens": None}, self.FALLBACK_MAX_TOKENS, True),
            ({"max_completion_tokens": None}, self.FALLBACK_MAX_TOKENS, True),
            (
                {"max_tokens": None, "max_completion_tokens": None},
                self.FALLBACK_MAX_TOKENS,
                True,
            ),
            ({"max_tokens": 128}, 128, False),
            ({"max_completion_tokens": 256}, 256, False),
            ({"max_tokens": 128, "max_completion_tokens": 256}, 128, False),
            ({"max_tokens": None, "max_completion_tokens": 256}, 256, False),
            ({"max_tokens": 128, "max_completion_tokens": None}, 128, False),
            ({"max_tokens": 0, "max_completion_tokens": 256}, 0, False),
            ({"max_tokens": None, "max_completion_tokens": 0}, 0, False),
        )
        for fields, response_limit, uses_fallback in cases:
            with self.subTest(fields=fields):
                self.log.reset_mock()

                result = await self.tokenizer.estimate_tokens(
                    self._image_request(**fields)
                )

                image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                self.assertEqual(
                    result,
                    self._expected_total(response_limit, image_count=2),
                )
                self._assert_image_estimation_log(2, image_tokens, result)
                if uses_fallback:
                    self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)
                else:
                    self.log.warning.assert_not_called()

    async def test_empty_token_array_preserves_image_allowance_and_overhead(self):
        self.process.communicate.return_value = (b"[]", b"")

        result = await self.tokenizer.estimate_tokens(
            self._image_request(max_tokens=128)
        )

        self.assertEqual(
            result,
            self._expected_total(128, token_count=0, image_count=2),
        )
        self._assert_image_estimation_log(
            2, 2 * self.DEFAULT_IMAGE_TOKENS, result
        )

    async def test_image_estimation_does_not_modify_request(self):
        request_data = self._image_request(
            max_tokens=None,
            stream=True,
            temperature=0.7,
        )
        original = copy.deepcopy(request_data)

        first_result = await self.tokenizer.estimate_tokens(request_data)
        second_result = await self.tokenizer.estimate_tokens(request_data)

        self.assertEqual(request_data, original)
        self.assertEqual(first_result, second_result)
        self.assertEqual(
            first_result,
            self._expected_total(self.FALLBACK_MAX_TOKENS, image_count=2),
        )
        self.assertNotIn("default_image_tokens", request_data)
        self.assertNotIn("image_tokens", request_data)

    async def test_invalid_output_preserves_image_allowance(self):
        for response_limit in (None, 128, 0):
            for stdout in (
                b"",
                b"No token array",
                b"[10, 20",
                b"[invalid]",
            ):
                with self.subTest(
                    response_limit=response_limit, stdout=stdout
                ):
                    self.log.reset_mock()
                    self.process.communicate.return_value = (stdout, b"")

                    result = await self.tokenizer.estimate_tokens(
                        self._image_request(max_tokens=response_limit)
                    )

                    effective_limit = (
                        self.FALLBACK_MAX_TOKENS
                        if response_limit is None
                        else response_limit
                    )
                    image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                    self.assertEqual(result, effective_limit + image_tokens)
                    self._assert_image_estimation_log(2, image_tokens, result)
                    if response_limit is None:
                        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)
                    else:
                        self.log.warning.assert_not_called()

    async def test_process_failures_preserve_image_allowance(self):
        for response_limit in (None, 128, 0):
            for failure in ("spawn", "communicate"):
                with self.subTest(
                    response_limit=response_limit, failure=failure
                ):
                    self.log.reset_mock()
                    self.spawn.side_effect = None
                    self.process.communicate.side_effect = None
                    if failure == "spawn":
                        self.spawn.side_effect = OSError(
                            "Tokenizer executable unavailable"
                        )
                    else:
                        self.process.communicate.side_effect = OSError(
                            "Tokenizer pipe failed"
                        )
                    request_data = self._image_request(
                        max_tokens=response_limit
                    )
                    original = copy.deepcopy(request_data)

                    result = await self.tokenizer.estimate_tokens(request_data)

                    effective_limit = (
                        self.FALLBACK_MAX_TOKENS
                        if response_limit is None
                        else response_limit
                    )
                    image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                    self.assertEqual(result, effective_limit + image_tokens)
                    self.assertEqual(request_data, original)
                    self._assert_image_estimation_log(2, image_tokens, result)

    async def test_parse_failure_preserves_image_allowance(self):
        request_data = self._image_request(max_tokens=128)

        with patch(
            "engine.llamacpp_standalone_tokenizer."
            "parse_openai_request_content",
            side_effect=ValueError("Invalid request content"),
        ):
            result = await self.tokenizer.estimate_tokens(request_data)

        image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(result, 1 + image_tokens)
        self.spawn.assert_not_awaited()
        self._assert_image_estimation_log(2, image_tokens, result)


if __name__ == "__main__":
    unittest.main()
