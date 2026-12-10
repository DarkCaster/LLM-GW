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


if __name__ == "__main__":
    unittest.main()
