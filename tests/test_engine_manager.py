import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from engine.engine_client import EngineClient
from engine.engine_manager import EngineManager


class TestEngineManager(unittest.IsolatedAsyncioTestCase):
    MODEL_NAME = "test-model"
    IDLE_TIMEOUT = 120.0

    def setUp(self):
        self.session = MagicMock(spec=aiohttp.ClientSession)
        self.cfg = MagicMock()
        self.contexts = [4096, 8192, 16384]

        self.cfg.get_table_seq.side_effect = self._get_table_seq
        self.cfg.get.side_effect = self._get
        self.cfg.get_int.side_effect = self._get_int

        self.log = MagicMock()
        with patch(
            "engine.engine_manager.logger.get_logger", return_value=self.log
        ):
            self.manager = EngineManager("test", self.session, self.cfg)

        self.client = MagicMock(spec=EngineClient)
        self.client.check_health = AsyncMock(return_value=True)

        # Exercise real selection and reuse logic without spawning processes.
        self.manager.stop_current_engine = AsyncMock(
            wraps=self.manager.stop_current_engine
        )
        self.manager._start_new_engine = AsyncMock(
            side_effect=self._start_new_engine
        )

    def _get_table_seq(self, key):
        if key == "models":
            return [1]
        if key == "models.1.variants":
            return list(range(1, len(self.contexts) + 1))
        return []

    def _get(self, key, default=None):
        values = {
            "models.1.name": self.MODEL_NAME,
            "models.1.engine": "llama.cpp",
        }
        return values.get(key, default)

    def _get_int(self, key, default=None):
        for index, context in enumerate(self.contexts, start=1):
            if key == f"models.1.variants.{index}.context":
                return context
        return default

    async def _start_new_engine(
        self, model_name, required_config, engine_type
    ):
        self.manager._current_engine_client = self.client
        self.manager._current_model_name = model_name
        self.manager._current_config = required_config
        self.manager._current_engine_type = engine_type
        self.manager._current_idle_timeout = self.IDLE_TIMEOUT

    def _set_running_variant(self, variant_index):
        self.manager._current_engine_client = self.client
        self.manager._current_model_name = self.MODEL_NAME
        self.manager._current_config = {
            "operation": "text_query",
            "context_size_required": self.contexts[variant_index - 1],
            "variant_index": variant_index,
        }
        self.manager._current_engine_type = "llama.cpp"
        self.manager._current_idle_timeout = self.IDLE_TIMEOUT

    async def _ensure_engine(self, context_required):
        config = {
            "operation": "text_query",
            "context_size_required": context_required,
        }
        result = await self.manager.ensure_engine(self.MODEL_NAME, config)
        return config, result

    def _assert_started_variant(self, config, result, variant_index):
        self.assertEqual(config["variant_index"], variant_index)
        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.manager.stop_current_engine.assert_awaited_once_with()
        self.manager._start_new_engine.assert_awaited_once_with(
            self.MODEL_NAME, config, "llama.cpp"
        )

    def _assert_context_warning(self, required_context, selected_context):
        self.log.warning.assert_called()
        # Support both f-strings and logging's deferred %-formatting.
        messages = []
        for call in self.log.warning.call_args_list:
            message = str(call.args[0])
            if len(call.args) > 1:
                message = message % call.args[1:]
            messages.append(message)

        self.assertTrue(
            any(
                self.MODEL_NAME in message
                and str(required_context) in message
                and str(selected_context) in message
                for message in messages
            ),
            f"Expected warning with model and context sizes, got: {messages!r}",
        )

    async def test_selects_first_suitable_variant(self):
        config, result = await self._ensure_engine(6000)

        self._assert_started_variant(config, result, 2)
        self.log.warning.assert_not_called()

    async def test_preserves_configuration_order_for_suitable_variants(self):
        self.contexts = [8192, 4096, 16384]

        config, result = await self._ensure_engine(3000)

        # Selection remains first suitable, not smallest suitable.
        self._assert_started_variant(config, result, 1)
        self.log.warning.assert_not_called()

    async def test_exact_context_match_does_not_warn(self):
        config, result = await self._ensure_engine(8192)

        self._assert_started_variant(config, result, 2)
        self.log.warning.assert_not_called()

    async def test_exact_maximum_context_match_does_not_warn(self):
        config, result = await self._ensure_engine(16384)

        self._assert_started_variant(config, result, 3)
        self.log.warning.assert_not_called()

    async def test_selects_largest_variant_when_required_context_is_too_large(self):
        config, result = await self._ensure_engine(20000)

        self._assert_started_variant(config, result, 3)
        self._assert_context_warning(20000, 16384)

    async def test_finds_largest_variant_in_unsorted_configuration(self):
        self.contexts = [8192, 16384, 4096]

        config, result = await self._ensure_engine(20000)

        self._assert_started_variant(config, result, 2)
        self._assert_context_warning(20000, 16384)

    async def test_selects_only_variant_when_required_context_is_too_large(self):
        self.contexts = [4096]

        config, result = await self._ensure_engine(20000)

        self._assert_started_variant(config, result, 1)
        self._assert_context_warning(20000, 4096)

    async def test_reuses_healthy_maximum_variant_for_oversized_request(self):
        self._set_running_variant(3)

        _, result = await self._ensure_engine(20000)

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.client.check_health.assert_awaited_once_with()
        self.manager.stop_current_engine.assert_not_awaited()
        self.manager._start_new_engine.assert_not_awaited()
        self._assert_context_warning(20000, 16384)

    async def test_reuses_maximum_variant_in_unsorted_configuration(self):
        self.contexts = [8192, 16384, 4096]
        self._set_running_variant(2)

        _, result = await self._ensure_engine(20000)

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.client.check_health.assert_awaited_once_with()
        self.manager.stop_current_engine.assert_not_awaited()
        self.manager._start_new_engine.assert_not_awaited()
        self._assert_context_warning(20000, 16384)

    async def test_reuses_only_variant_for_oversized_request(self):
        self.contexts = [4096]
        self._set_running_variant(1)

        _, result = await self._ensure_engine(20000)

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.client.check_health.assert_awaited_once_with()
        self.manager.stop_current_engine.assert_not_awaited()
        self.manager._start_new_engine.assert_not_awaited()
        self._assert_context_warning(20000, 4096)

    async def test_switches_from_smaller_variant_to_maximum_for_oversized_request(
        self,
    ):
        self._set_running_variant(1)

        config, result = await self._ensure_engine(20000)

        self._assert_started_variant(config, result, 3)
        self._assert_context_warning(20000, 16384)

    async def test_restarts_unhealthy_maximum_variant_for_oversized_request(self):
        self._set_running_variant(3)
        self.client.check_health.return_value = False

        config, result = await self._ensure_engine(20000)

        self.client.check_health.assert_awaited_once_with()
        self._assert_started_variant(config, result, 3)
        self._assert_context_warning(20000, 16384)

    async def test_reuses_sufficient_running_variant_without_warning(self):
        self._set_running_variant(2)

        _, result = await self._ensure_engine(8192)

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.client.check_health.assert_awaited_once_with()
        self.manager.stop_current_engine.assert_not_awaited()
        self.manager._start_new_engine.assert_not_awaited()
        self.log.warning.assert_not_called()

    async def test_two_oversized_estimates_do_not_restart_maximum_variant(self):
        # ModelSelector first uses a standalone estimate, then a server estimate.
        first_config, first_result = await self._ensure_engine(20000)
        self._assert_started_variant(first_config, first_result, 3)

        self.manager.stop_current_engine.reset_mock()
        self.manager._start_new_engine.reset_mock()
        self.log.warning.reset_mock()

        _, second_result = await self._ensure_engine(25000)

        self.assertEqual(second_result, (self.client, self.IDLE_TIMEOUT))
        self.client.check_health.assert_awaited_once_with()
        self.manager.stop_current_engine.assert_not_awaited()
        self.manager._start_new_engine.assert_not_awaited()
        self._assert_context_warning(25000, 16384)


class TestEngineManagerFallbackMaxTokens(unittest.IsolatedAsyncioTestCase):
    MODEL_NAME = "test-model"
    MODEL_FALLBACK = 8192

    def setUp(self):
        self.session = MagicMock(spec=aiohttp.ClientSession)
        self.cfg = MagicMock()
        # These are effective values after Lua validation and inheritance.
        self.values = {
            "server.fallback_max_tokens": 2048,
            "models.1.name": self.MODEL_NAME,
            "models.1.engine": "llama.cpp",
            "models.1.fallback_max_tokens": self.MODEL_FALLBACK,
            "models.1.tokenization.binary": "/unused/llama-tokenize",
            "models.1.tokenization.extra_tokens_per_message": 8,
            "models.1.tokenization.extra_tokens": 16,
        }
        self.tokenizer_args = ["--stdin", "--ids", "-m", "/unused/model.gguf"]
        self.lists = {
            "models.1.tokenization.final_args": self.tokenizer_args,
        }
        for index, context, fallback in (
            (1, 16384, self.MODEL_FALLBACK),
            (2, 32768, 1024),
        ):
            key = f"models.1.variants.{index}"
            self.values.update(
                {
                    f"{key}.binary": "/unused/llama-server",
                    f"{key}.connect": "http://127.0.0.1:8080",
                    f"{key}.context": context,
                    f"{key}.fallback_max_tokens": fallback,
                    f"{key}.health_check_timeout": 5.0,
                    f"{key}.engine_startup_timeout": 60.0,
                    f"{key}.engine_idle_timeout": 120.0,
                }
            )
            self.lists[f"{key}.args"] = ["-c", str(context)]

        self.cfg.get.side_effect = self._get
        self.cfg.get_int.side_effect = self._get
        self.cfg.get_float.side_effect = self._get
        self.cfg.get_list.side_effect = lambda key: self.lists.get(key, [])
        self.cfg.get_table_seq.side_effect = lambda key: {
            "models": [1],
            "models.1.variants": [1, 2],
        }.get(key, [])
        self.cfg.get_type.return_value = "table"

        self.log = MagicMock()
        logger_patch = patch("logger.get_logger", return_value=self.log)
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

        self.manager = EngineManager("fallback", self.session, self.cfg)
        self.manager._wait_for_engine_ready = AsyncMock()

        process_patch = patch("engine.engine_manager.EngineProcess")
        self.process_class = process_patch.start()
        self.addCleanup(process_patch.stop)
        self.process = self.process_class.return_value
        self.process.start = AsyncMock()
        self.process.stop = AsyncMock()

    def _get(self, key, default=None):
        return self.values.get(key, default)

    async def test_local_tokenizer_receives_model_fallback(self):
        with patch(
            "engine.engine_manager.LlamaStandaloneTokenizer"
        ) as tokenizer_class:
            tokenizer = await self.manager.ensure_local_tokenizer(self.MODEL_NAME)

        tokenizer_class.assert_called_once_with(
            8,
            16,
            "/unused/llama-tokenize",
            self.tokenizer_args,
            fallback_max_tokens=self.MODEL_FALLBACK,
        )
        self.assertIs(tokenizer, tokenizer_class.return_value)
        self.process_class.assert_not_called()

    async def test_local_tokenizer_is_not_created_for_running_model(self):
        self.manager._current_model_name = self.MODEL_NAME

        with patch(
            "engine.engine_manager.LlamaStandaloneTokenizer"
        ) as tokenizer_class:
            tokenizer = await self.manager.ensure_local_tokenizer(self.MODEL_NAME)

        self.assertIsNone(tokenizer)
        tokenizer_class.assert_not_called()

    async def test_local_tokenizer_is_not_created_without_configuration(self):
        self.cfg.get_type.return_value = "none"

        with patch(
            "engine.engine_manager.LlamaStandaloneTokenizer"
        ) as tokenizer_class:
            tokenizer = await self.manager.ensure_local_tokenizer(self.MODEL_NAME)

        self.assertIsNone(tokenizer)
        tokenizer_class.assert_not_called()

    async def test_engine_client_receives_selected_variant_fallback(self):
        for required_context, variant_index, expected_fallback in (
            (10000, 1, self.MODEL_FALLBACK),
            (20000, 2, 1024),
        ):
            with self.subTest(variant_index=variant_index):
                await self.manager.stop_current_engine()
                config = {
                    "operation": "text_query",
                    "context_size_required": required_context,
                }

                with patch(
                    "engine.engine_manager.LlamaCppEngineClient"
                ) as client_class:
                    client, timeout = await self.manager.ensure_engine(
                        self.MODEL_NAME, config
                    )

                self.assertEqual(config["variant_index"], variant_index)
                client_class.assert_called_once_with(
                    self.session,
                    "http://127.0.0.1:8080",
                    5.0,
                    fallback_max_tokens=expected_fallback,
                )
                self.assertIs(client, client_class.return_value)
                self.assertEqual(timeout, 120.0)

    async def test_local_tokenizer_uses_model_fallback_in_estimation(self):
        tokenizer = await self.manager.ensure_local_tokenizer(self.MODEL_NAME)
        process = MagicMock()
        process.communicate = AsyncMock(return_value=(b"[10, 20, 30]", b""))

        with patch(
            "engine.llamacpp_standalone_tokenizer.asyncio.subprocess."
            "create_subprocess_exec",
            new_callable=AsyncMock,
            return_value=process,
        ):
            result = await tokenizer.estimate_tokens(
                {"messages": [{"role": "user", "content": "Hello"}]}
            )

        self.assertEqual(result, 3 + self.MODEL_FALLBACK + 8 + 16)
        self.log.warning.assert_called_once()

    async def test_engine_client_uses_variant_fallback_in_estimation(self):
        config = {
            "operation": "text_query",
            "context_size_required": 20000,
        }
        client, _ = await self.manager.ensure_engine(self.MODEL_NAME, config)

        responses = []
        for payload in (
            {"prompt": "Templated prompt"},
            {"tokens": [10, 20, 30]},
        ):
            response = MagicMock(spec=aiohttp.ClientResponse)
            response.status = 200
            response.json = AsyncMock(return_value=payload)
            context_manager = MagicMock()
            context_manager.__aenter__ = AsyncMock(return_value=response)
            context_manager.__aexit__ = AsyncMock(return_value=False)
            responses.append(context_manager)
        self.session.post.side_effect = responses

        result = await client.estimate_tokens(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )

        self.assertEqual(config["variant_index"], 2)
        self.assertEqual(result, 3 + 1024)
        self.log.warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
