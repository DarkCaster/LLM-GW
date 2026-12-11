import copy
import unittest
from unittest.mock import MagicMock, patch

from engine.utils import (
    count_openai_request_images,
    parse_openai_request_content,
)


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

    def test_images_do_not_change_text_parsing_or_response_allowance(self):
        request_data = {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe "},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.com/image.png"
                            },
                        },
                        {"type": "text", "text": "these images."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,aW1hZ2U="
                            },
                        },
                    ],
                },
            ],
            "max_tokens": 128,
        }
        original = copy.deepcopy(request_data)

        result = parse_openai_request_content(
            request_data,
            fallback_max_tokens=self.FALLBACK_MAX_TOKENS,
        )

        # Preserve the existing count of text content items. Image allowances
        # are added by estimators, not by this parser.
        self.assertEqual(
            result,
            ("messages", "Be helpful.Describe these images.", 128, 3),
        )
        self.assertEqual(count_openai_request_images(request_data), 2)
        self.assertEqual(request_data, original)
        self.log.warning.assert_not_called()

    def test_image_only_message_still_uses_response_fallback(self):
        request_data = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.com/image.png"
                            },
                        }
                    ],
                }
            ]
        }

        result = parse_openai_request_content(
            request_data,
            fallback_max_tokens=self.FALLBACK_MAX_TOKENS,
        )

        self.assertEqual(
            result,
            ("messages", "", self.FALLBACK_MAX_TOKENS, 0),
        )
        self.assertEqual(count_openai_request_images(request_data), 1)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    def test_embedding_input_parsing_is_unchanged(self):
        for input_data, content_type, prompt, message_count in (
            ("Hello", "input_str", "Hello", 1),
            (["Hello", " world"], "input_list", "Hello world", 2),
        ):
            with self.subTest(input_data=input_data):
                result = parse_openai_request_content(
                    {"input": input_data},
                    fallback_max_tokens=self.FALLBACK_MAX_TOKENS,
                )

                self.assertEqual(
                    result,
                    (content_type, prompt, 1, message_count),
                )
                self.log.warning.assert_not_called()


class TestCountOpenAIRequestImages(unittest.TestCase):
    IMAGE_URL = "https://example.com/image.png"
    DATA_URL = "data:image/png;base64,aW1hZ2U="

    def _image(self, url=None, **fields):
        image_url = {"url": self.IMAGE_URL if url is None else url}
        image_url.update(fields)
        return {"type": "image_url", "image_url": image_url}

    def _request(self, content):
        return {"messages": [{"role": "user", "content": content}]}

    def test_missing_or_non_list_messages_return_zero(self):
        for request_data in (
            {},
            {"messages": None},
            {"messages": ""},
            {"messages": {}},
            {"messages": 42},
            {"messages": []},
        ):
            with self.subTest(request_data=request_data):
                self.assertEqual(
                    count_openai_request_images(request_data), 0
                )

    def test_text_only_messages_return_zero(self):
        request_data = {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": self.IMAGE_URL},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": self.DATA_URL}],
                },
            ]
        }

        self.assertEqual(count_openai_request_images(request_data), 0)

    def test_single_remote_image_is_counted(self):
        request_data = self._request([self._image()])

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_single_inline_image_is_counted(self):
        request_data = self._request([self._image(self.DATA_URL)])

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_mixed_text_and_images_are_counted(self):
        request_data = self._request(
            [
                {"type": "text", "text": "Describe these images."},
                self._image(),
                {"type": "text", "text": "Compare them."},
                self._image(self.DATA_URL),
            ]
        )

        self.assertEqual(count_openai_request_images(request_data), 2)

    def test_images_are_counted_across_messages(self):
        request_data = {
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": [self._image()]},
                {"role": "assistant", "content": "Another image?"},
                {
                    "role": "user",
                    "content": [
                        self._image(self.DATA_URL),
                        self._image("https://example.com/other.jpg"),
                    ],
                },
            ]
        }

        self.assertEqual(count_openai_request_images(request_data), 3)

    def test_repeated_image_occurrences_are_not_deduplicated(self):
        image = self._image()
        request_data = {
            "messages": [
                {"role": "user", "content": [image, image]},
                {"role": "user", "content": [copy.deepcopy(image)]},
            ]
        }

        self.assertEqual(count_openai_request_images(request_data), 3)

    def test_image_detail_does_not_change_count(self):
        request_data = self._request(
            [
                self._image(detail="low"),
                self._image(detail="high"),
                self._image(detail="auto"),
            ]
        )

        self.assertEqual(count_openai_request_images(request_data), 3)

    def test_non_dictionary_messages_are_ignored(self):
        request_data = {
            "messages": [
                None,
                "invalid message",
                42,
                [],
                {"role": "user", "content": [self._image()]},
            ]
        }

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_missing_or_non_list_content_is_ignored(self):
        request_data = {
            "messages": [
                {},
                {"content": None},
                {"content": self.IMAGE_URL},
                {"content": self._image()},
                {"content": 42},
                {"content": []},
                {"content": [self._image()]},
            ]
        }

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_unrelated_content_items_are_ignored(self):
        request_data = self._request(
            [
                None,
                "image_url",
                42,
                [],
                {},
                {"type": "text", "text": self.IMAGE_URL},
                {
                    "type": "input_audio",
                    "input_audio": {"data": "audio", "format": "wav"},
                },
                {"image_url": {"url": self.IMAGE_URL}},
                self._image(),
            ]
        )

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_only_message_content_image_items_are_counted(self):
        request_data = {
            "input": [self._image()],
            "image_url": {"url": self.IMAGE_URL},
            "metadata": {"content": [self._image()]},
            "messages": [
                {
                    "role": "user",
                    "image_url": {"url": self.IMAGE_URL},
                    "content": [
                        {
                            "type": "text",
                            "text": "Not an image.",
                            "metadata": self._image(),
                        },
                        self._image(),
                    ],
                }
            ],
        }

        self.assertEqual(count_openai_request_images(request_data), 1)

    def test_embedding_text_inputs_have_no_images(self):
        for input_data in (
            "Hello",
            ["First text", "Second text"],
            [10, 20, 30],
            [[10, 20], [30, 40]],
        ):
            with self.subTest(input_data=input_data):
                self.assertEqual(
                    count_openai_request_images({"input": input_data}),
                    0,
                )

    def test_counting_does_not_modify_request(self):
        request_data = {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe these images."},
                        self._image(detail="high"),
                        self._image(self.DATA_URL),
                    ],
                },
            ],
            "max_tokens": None,
            "stream": True,
        }
        original = copy.deepcopy(request_data)

        self.assertEqual(count_openai_request_images(request_data), 2)
        self.assertEqual(count_openai_request_images(request_data), 2)
        self.assertEqual(request_data, original)


if __name__ == "__main__":
    unittest.main()
