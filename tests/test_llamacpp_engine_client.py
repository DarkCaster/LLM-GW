import copy
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from engine.llamacpp_engine_client import LlamaCppEngineClient


class TestLlamaCppEngineClientTokenEstimation(unittest.IsolatedAsyncioTestCase):
    BASE_URL = "http://127.0.0.1:8080"
    FALLBACK_MAX_TOKENS = 2048
    DEFAULT_IMAGE_TOKENS = 4096

    def setUp(self):
        self.log = MagicMock()
        logger_patch = patch(
            "engine.engine_client.logger.get_logger",
            return_value=self.log,
        )
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

        self.session = MagicMock(spec=aiohttp.ClientSession)
        self.client = self._make_client(self.FALLBACK_MAX_TOKENS)

    def _make_client(self, fallback_max_tokens, default_image_tokens=None):
        if default_image_tokens is None:
            default_image_tokens = self.DEFAULT_IMAGE_TOKENS
        return LlamaCppEngineClient(
            self.session,
            self.BASE_URL,
            health_check_timeout=5.0,
            fallback_max_tokens=fallback_max_tokens,
            default_image_tokens=default_image_tokens,
        )

    def _response(self, payload, status=200):
        response = MagicMock(spec=aiohttp.ClientResponse)
        response.status = status
        response.json = AsyncMock(return_value=payload)

        context_manager = MagicMock()
        context_manager.__aenter__ = AsyncMock(return_value=response)
        context_manager.__aexit__ = AsyncMock(return_value=False)
        return context_manager

    def _prepare_successful_estimation(self, tokens=None):
        if tokens is None:
            tokens = [10, 20, 30]

        self.session.post.side_effect = [
            self._response({"prompt": "Templated prompt"}),
            self._response({"tokens": tokens}),
        ]
        return len(tokens)

    def _request(self, **fields):
        request_data = {
            "messages": [{"role": "user", "content": "Hello"}],
        }
        request_data.update(fields)
        return request_data

    def _assert_fallback_warning(self, expected_limit):
        self.log.warning.assert_called_once()
        call = self.log.warning.call_args
        message = str(call.args[0])
        if len(call.args) > 1:
            message = message % call.args[1:]
        self.assertIn(str(expected_limit), message)

    async def test_missing_limits_add_configured_fallback_to_prompt_tokens(self):
        token_count = self._prepare_successful_estimation()

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, token_count + self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_null_limits_use_configured_fallback(self):
        for fields in (
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
        ):
            with self.subTest(fields=fields):
                self.log.reset_mock()
                token_count = self._prepare_successful_estimation()

                result = await self.client.estimate_tokens(self._request(**fields))

                self.assertEqual(result, token_count + self.FALLBACK_MAX_TOKENS)
                self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_different_client_fallback_values_affect_total(self):
        for fallback in (1, 512, 4096, 8192):
            with self.subTest(fallback=fallback):
                self.log.reset_mock()
                client = self._make_client(fallback)
                token_count = self._prepare_successful_estimation()

                result = await client.estimate_tokens(self._request())

                self.assertEqual(result, token_count + fallback)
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
            ({"max_tokens": self.FALLBACK_MAX_TOKENS}, self.FALLBACK_MAX_TOKENS),
        )

        for fields, expected_limit in cases:
            with self.subTest(fields=fields):
                self.log.reset_mock()
                token_count = self._prepare_successful_estimation()

                result = await self.client.estimate_tokens(self._request(**fields))

                self.assertEqual(result, token_count + expected_limit)
                self.log.warning.assert_not_called()

    async def test_applies_chat_template_before_tokenization(self):
        self._prepare_successful_estimation()
        request_data = self._request()

        await self.client.estimate_tokens(request_data)

        self.assertEqual(self.session.post.call_count, 2)
        template_call, tokenize_call = self.session.post.call_args_list

        self.assertEqual(
            template_call.args,
            (f"{self.BASE_URL}/apply-template",),
        )
        self.assertEqual(
            template_call.kwargs["json"],
            {"messages": request_data["messages"]},
        )
        self.assertEqual(
            tokenize_call.args,
            (f"{self.BASE_URL}/tokenize",),
        )
        self.assertEqual(
            tokenize_call.kwargs["json"],
            {"content": "Templated prompt"},
        )

    async def test_estimation_does_not_insert_fallback_into_request(self):
        self._prepare_successful_estimation()
        request_data = self._request()

        await self.client.estimate_tokens(request_data)

        self.assertEqual(
            request_data,
            {"messages": [{"role": "user", "content": "Hello"}]},
        )

    async def test_empty_token_array_returns_fallback(self):
        self._prepare_successful_estimation(tokens=[])

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_template_http_error_returns_configured_fallback(self):
        self.session.post.side_effect = [
            self._response({"error": "Template unavailable"}, status=500),
        ]

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self.assertEqual(self.session.post.call_count, 1)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_missing_template_prompt_returns_configured_fallback(self):
        self.session.post.side_effect = [self._response({})]

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_tokenization_http_error_returns_configured_fallback(self):
        self.session.post.side_effect = [
            self._response({"prompt": "Templated prompt"}),
            self._response({"error": "Tokenization unavailable"}, status=500),
        ]

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_invalid_token_array_returns_configured_fallback(self):
        for payload in ({}, {"tokens": None}, {"tokens": "invalid"}):
            with self.subTest(payload=payload):
                self.log.reset_mock()
                self.session.post.side_effect = [
                    self._response({"prompt": "Templated prompt"}),
                    self._response(payload),
                ]

                result = await self.client.estimate_tokens(self._request())

                self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
                self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_template_connection_error_returns_configured_fallback(self):
        self.session.post.side_effect = aiohttp.ClientConnectionError(
            "Connection refused"
        )

        result = await self.client.estimate_tokens(self._request())

        self.assertEqual(result, self.FALLBACK_MAX_TOKENS)
        self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)

    async def test_http_error_preserves_explicit_response_limit(self):
        self.session.post.side_effect = [
            self._response({"error": "Template unavailable"}, status=500),
        ]

        result = await self.client.estimate_tokens(self._request(max_tokens=512))

        self.assertEqual(result, 512)
        self.log.warning.assert_not_called()


    def _image(self, url="https://example.com/image.png"):
        return {"type": "image_url", "image_url": {"url": url}}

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
            ],
        )
        request_data.update(fields)
        return request_data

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

    async def test_text_only_estimate_logs_zero_image_allowance(self):
        token_count = self._prepare_successful_estimation()

        result = await self.client.estimate_tokens(self._request(max_tokens=128))

        self.assertEqual(result, token_count + 128)
        self._assert_image_estimation_log(0, 0, result)

    async def test_remote_and_inline_images_add_fixed_allowances(self):
        token_count = self._prepare_successful_estimation()

        result = await self.client.estimate_tokens(
            self._image_request(max_tokens=128)
        )

        image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(result, token_count + 128 + image_tokens)
        self._assert_image_estimation_log(2, image_tokens, result)
        self.log.warning.assert_not_called()

    async def test_single_image_adds_one_allowance(self):
        token_count = self._prepare_successful_estimation()
        request_data = self._request(
            messages=[{"role": "user", "content": [self._image()]}],
            max_tokens=128,
        )

        result = await self.client.estimate_tokens(request_data)

        self.assertEqual(result, token_count + 128 + self.DEFAULT_IMAGE_TOKENS)
        self._assert_image_estimation_log(1, self.DEFAULT_IMAGE_TOKENS, result)

    async def test_image_allowance_uses_configured_value(self):
        for allowance in (1, 512, 2048, 8192):
            with self.subTest(allowance=allowance):
                self.log.reset_mock()
                client = self._make_client(
                    self.FALLBACK_MAX_TOKENS,
                    default_image_tokens=allowance,
                )
                token_count = self._prepare_successful_estimation()

                result = await client.estimate_tokens(
                    self._image_request(max_tokens=128)
                )

                self.assertEqual(result, token_count + 128 + 2 * allowance)
                self._assert_image_estimation_log(2, 2 * allowance, result)

    async def test_images_across_messages_and_repeated_urls_are_counted(self):
        token_count = self._prepare_successful_estimation()
        request_data = self._request(
            messages=[
                {"role": "system", "content": "Be helpful."},
                {
                    "role": "user",
                    "content": [self._image(), self._image()],
                },
                {"role": "assistant", "content": "Another image?"},
                {
                    "role": "user",
                    "content": [
                        self._image("data:image/png;base64,aW1hZ2U=")
                    ],
                },
            ],
            max_tokens=128,
        )

        result = await self.client.estimate_tokens(request_data)

        image_tokens = 3 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(result, token_count + 128 + image_tokens)
        self._assert_image_estimation_log(3, image_tokens, result)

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
            ({"max_tokens": 0, "max_completion_tokens": 256}, 0, False),
            ({"max_tokens": None, "max_completion_tokens": 0}, 0, False),
        )
        for fields, response_limit, uses_fallback in cases:
            with self.subTest(fields=fields):
                self.log.reset_mock()
                token_count = self._prepare_successful_estimation()

                result = await self.client.estimate_tokens(
                    self._image_request(**fields)
                )

                image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                self.assertEqual(
                    result, token_count + response_limit + image_tokens
                )
                self._assert_image_estimation_log(2, image_tokens, result)
                if uses_fallback:
                    self._assert_fallback_warning(self.FALLBACK_MAX_TOKENS)
                else:
                    self.log.warning.assert_not_called()

    async def test_empty_text_token_array_preserves_image_allowance(self):
        self._prepare_successful_estimation(tokens=[])

        result = await self.client.estimate_tokens(
            self._image_request(max_tokens=128)
        )

        image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
        self.assertEqual(result, 128 + image_tokens)
        self._assert_image_estimation_log(2, image_tokens, result)

    async def test_image_estimation_preserves_request_and_template_payload(self):
        self._prepare_successful_estimation()
        request_data = self._image_request()
        original = copy.deepcopy(request_data)

        await self.client.estimate_tokens(request_data)

        self.assertEqual(request_data, original)
        template_call, tokenize_call = self.session.post.call_args_list
        self.assertEqual(
            template_call.args, (f"{self.BASE_URL}/apply-template",)
        )
        self.assertEqual(
            template_call.kwargs["json"], {"messages": original["messages"]}
        )
        self.assertEqual(tokenize_call.args, (f"{self.BASE_URL}/tokenize",))
        self.assertEqual(
            tokenize_call.kwargs["json"], {"content": "Templated prompt"}
        )

    async def test_template_failures_preserve_image_allowance(self):
        for response_limit in (None, 128, 0):
            for failure in ("http", "connection", "json", "missing", "invalid"):
                with self.subTest(
                    response_limit=response_limit, failure=failure
                ):
                    self.log.reset_mock()
                    self.session.post.reset_mock()
                    if failure == "connection":
                        self.session.post.side_effect = (
                            aiohttp.ClientConnectionError("Connection refused")
                        )
                    else:
                        response = self._response(
                            {} if failure != "invalid" else [],
                            status=500 if failure == "http" else 200,
                        )
                        if failure == "json":
                            response.__aenter__.return_value.json.side_effect = (
                                ValueError("Invalid JSON")
                            )
                        self.session.post.side_effect = [response]

                    result = await self.client.estimate_tokens(
                        self._image_request(max_tokens=response_limit)
                    )

                    effective_limit = (
                        self.FALLBACK_MAX_TOKENS
                        if response_limit is None
                        else response_limit
                    )
                    image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                    self.assertEqual(result, effective_limit + image_tokens)
                    self.assertEqual(self.session.post.call_count, 1)
                    self._assert_image_estimation_log(2, image_tokens, result)

    async def test_tokenization_failures_preserve_image_allowance(self):
        for failure in (
            "http",
            "connection",
            "json",
            "invalid_object",
            "missing_tokens",
            "null_tokens",
            "invalid_tokens",
        ):
            with self.subTest(failure=failure):
                self.log.reset_mock()
                self.session.post.reset_mock()
                payload = {
                    "invalid_object": [],
                    "missing_tokens": {},
                    "null_tokens": {"tokens": None},
                    "invalid_tokens": {"tokens": "invalid"},
                }.get(failure, {})
                tokenize_response = self._response(
                    payload, status=500 if failure == "http" else 200
                )
                if failure == "json":
                    tokenize_response.__aenter__.return_value.json.side_effect = (
                        ValueError("Invalid JSON")
                    )
                self.session.post.side_effect = [
                    self._response({"prompt": "Templated prompt"}),
                    (
                        aiohttp.ClientConnectionError("Connection refused")
                        if failure == "connection"
                        else tokenize_response
                    ),
                ]

                result = await self.client.estimate_tokens(
                    self._image_request(max_tokens=128)
                )

                image_tokens = 2 * self.DEFAULT_IMAGE_TOKENS
                self.assertEqual(result, 128 + image_tokens)
                self.assertEqual(self.session.post.call_count, 2)
                self._assert_image_estimation_log(2, image_tokens, result)
                self.log.warning.assert_not_called()


class TestLlamaCppEngineClientRequestForwarding(unittest.IsolatedAsyncioTestCase):
    BASE_URL = "http://127.0.0.1:8080"
    FALLBACK_MAX_TOKENS = 2048
    COMPLETION_PATHS = ("/v1/chat/completions", "/v1/completions")

    def setUp(self):
        logger_patch = patch(
            "engine.engine_client.logger.get_logger",
            return_value=MagicMock(),
        )
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

        self.response = MagicMock(spec=aiohttp.ClientResponse)
        self.session = MagicMock(spec=aiohttp.ClientSession)
        # forward_request schedules the POST coroutine with asyncio.create_task.
        self.session.post = AsyncMock(return_value=self.response)
        self.client = self._make_client(self.FALLBACK_MAX_TOKENS)

    def _make_client(self, fallback_max_tokens):
        return LlamaCppEngineClient(
            self.session,
            self.BASE_URL,
            health_check_timeout=5.0,
            fallback_max_tokens=fallback_max_tokens,
            default_image_tokens=2048,
        )

    def _request(self, path, **fields):
        request_data = {"model": "test-model"}
        if path == "/v1/chat/completions":
            request_data["messages"] = [{"role": "user", "content": "Hello"}]
        elif path == "/v1/completions":
            request_data["prompt"] = "Hello"
        else:
            request_data["input"] = "Hello"
        request_data.update(fields)
        return request_data

    async def _forward(self, path, request_data, client=None):
        original = copy.deepcopy(request_data)
        self.session.post.reset_mock()

        result = await (client or self.client).forward_request(path, request_data)

        self.assertIs(result, self.response)
        self.session.post.assert_awaited_once()
        call = self.session.post.call_args
        self.assertEqual(call.args, (f"{self.BASE_URL}{path}",))
        self.assertEqual(
            call.kwargs["headers"],
            {"Content-Type": "application/json"},
        )
        self.assertEqual(request_data, original)
        return call.kwargs["json"]

    async def test_missing_limits_add_max_completion_tokens(self):
        for path in self.COMPLETION_PATHS:
            with self.subTest(path=path):
                request_data = self._request(path)

                forwarded = await self._forward(path, request_data)

                self.assertEqual(
                    forwarded,
                    {
                        **request_data,
                        "max_completion_tokens": self.FALLBACK_MAX_TOKENS,
                    },
                )
                self.assertNotIn("max_tokens", forwarded)
                self.assertIsNot(forwarded, request_data)

    async def test_null_limits_add_max_completion_tokens(self):
        cases = (
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
        )
        for path in self.COMPLETION_PATHS:
            for fields in cases:
                with self.subTest(path=path, fields=fields):
                    request_data = self._request(path, **fields)

                    forwarded = await self._forward(path, request_data)

                    self.assertEqual(
                        forwarded,
                        {
                            **request_data,
                            "max_completion_tokens": self.FALLBACK_MAX_TOKENS,
                        },
                    )
                    self.assertIsNot(forwarded, request_data)

    async def test_explicit_limits_are_forwarded_unchanged(self):
        cases = (
            {"max_tokens": 512},
            {"max_completion_tokens": 1024},
            {"max_tokens": 512, "max_completion_tokens": 1024},
            {"max_tokens": None, "max_completion_tokens": 1024},
            {"max_tokens": 512, "max_completion_tokens": None},
            {"max_tokens": self.FALLBACK_MAX_TOKENS},
            {"max_completion_tokens": self.FALLBACK_MAX_TOKENS},
        )
        for path in self.COMPLETION_PATHS:
            for fields in cases:
                with self.subTest(path=path, fields=fields):
                    request_data = self._request(path, **fields)

                    forwarded = await self._forward(path, request_data)

                    self.assertEqual(forwarded, request_data)

    async def test_zero_limits_do_not_trigger_fallback(self):
        cases = (
            {"max_tokens": 0},
            {"max_completion_tokens": 0},
            {"max_tokens": 0, "max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": 0},
            {"max_tokens": 0, "max_completion_tokens": 1024},
            {"max_tokens": 512, "max_completion_tokens": 0},
            {"max_tokens": 0, "max_completion_tokens": 0},
        )
        for path in self.COMPLETION_PATHS:
            for fields in cases:
                with self.subTest(path=path, fields=fields):
                    request_data = self._request(path, **fields)

                    forwarded = await self._forward(path, request_data)

                    self.assertEqual(forwarded, request_data)

    async def test_uses_selected_client_fallback(self):
        for path in self.COMPLETION_PATHS:
            for fallback in (1, 512, 4096, 8192):
                with self.subTest(path=path, fallback=fallback):
                    client = self._make_client(fallback)
                    request_data = self._request(path)

                    forwarded = await self._forward(path, request_data, client)

                    self.assertEqual(
                        forwarded,
                        {**request_data, "max_completion_tokens": fallback},
                    )

    async def test_embedding_requests_are_forwarded_unchanged(self):
        path = "/v1/embeddings"
        cases = (
            {},
            {"max_tokens": None},
            {"max_completion_tokens": None},
            {"max_tokens": None, "max_completion_tokens": None},
            {"max_tokens": 512},
            {"max_completion_tokens": 1024},
            {"max_tokens": 0},
            {"max_completion_tokens": 0},
        )
        for fields in cases:
            with self.subTest(fields=fields):
                request_data = self._request(path, **fields)

                forwarded = await self._forward(path, request_data)

                self.assertEqual(forwarded, request_data)

    async def test_other_endpoints_do_not_receive_completion_fallback(self):
        for path in ("/tokenize", "/apply-template", "/v1/other"):
            with self.subTest(path=path):
                request_data = self._request(path)

                forwarded = await self._forward(path, request_data)

                self.assertEqual(forwarded, request_data)
                self.assertNotIn("max_completion_tokens", forwarded)

    async def test_preserves_other_completion_fields(self):
        path = "/v1/chat/completions"
        request_data = self._request(
            path,
            stream=True,
            temperature=0.7,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
        )

        forwarded = await self._forward(path, request_data)

        self.assertEqual(
            forwarded,
            {
                **request_data,
                "max_completion_tokens": self.FALLBACK_MAX_TOKENS,
            },
        )

    async def test_image_content_is_forwarded_without_image_token_settings(self):
        path = "/v1/chat/completions"
        for fields in ({}, {"max_tokens": 128}):
            with self.subTest(fields=fields):
                request_data = self._request(
                    path,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe these."},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "https://example.com/image.png",
                                        "detail": "high",
                                    },
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,aW1hZ2U="
                                    },
                                },
                            ],
                        }
                    ],
                    **fields,
                )

                forwarded = await self._forward(path, request_data)

                expected = copy.deepcopy(request_data)
                if not fields:
                    expected["max_completion_tokens"] = self.FALLBACK_MAX_TOKENS
                self.assertEqual(forwarded, expected)
                self.assertNotIn("default_image_tokens", forwarded)
                self.assertNotIn("image_tokens", forwarded)

    async def test_same_request_can_use_different_client_fallbacks(self):
        path = "/v1/chat/completions"
        request_data = self._request(path)

        first_forwarded = await self._forward(
            path, request_data, self._make_client(512)
        )
        second_forwarded = await self._forward(
            path, request_data, self._make_client(8192)
        )

        self.assertEqual(first_forwarded["max_completion_tokens"], 512)
        self.assertEqual(second_forwarded["max_completion_tokens"], 8192)
        self.assertNotIn("max_completion_tokens", request_data)


if __name__ == "__main__":
    unittest.main()
