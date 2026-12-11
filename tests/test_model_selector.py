import copy
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from engine.engine_client import EngineClient
from engine.engine_manager import EngineManager
from engine.standalone_tokenizer import StandaloneTokenizer
from models.model_selector import ModelSelector


class TestModelSelectorImageTokenEstimation(unittest.IsolatedAsyncioTestCase):
    MODEL_NAME = "test-model"
    IDLE_TIMEOUT = 120.0

    def setUp(self):
        logger_patch = patch("models.model_selector.logger.get_logger")
        logger_patch.start()
        self.addCleanup(logger_patch.stop)

        self.is_primary = True
        self.cfg = MagicMock()
        self.cfg.get_table_seq.return_value = [1]
        self.cfg.get.side_effect = lambda key, default=None: {
            "models.1.name": self.MODEL_NAME,
        }.get(key, default)
        self.cfg.get_bool.side_effect = lambda key, default=None: {
            "models.1.primary": self.is_primary,
        }.get(key, default)

        self.client = MagicMock(spec=EngineClient)
        self.client.estimate_tokens = AsyncMock(return_value=9000)

        self.primary_manager = self._make_manager()
        self.secondary_manager = self._make_manager()
        self.selector = ModelSelector(
            self.primary_manager,
            self.secondary_manager,
            self.cfg,
        )

    def _make_manager(self):
        manager = MagicMock(spec=EngineManager)
        manager.ensure_engine = AsyncMock(
            return_value=(self.client, self.IDLE_TIMEOUT)
        )
        manager.ensure_local_tokenizer = AsyncMock(return_value=None)
        return manager

    def _image_messages(self):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe these images."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image.png"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,aW1hZ2U="
                        },
                    },
                ],
            }
        ]

    async def _assert_embeddings_skip_estimation(self, is_primary):
        self.is_primary = is_primary
        request_data = {
            "model": self.MODEL_NAME,
            "input": ["First text", "Second text"],
            # Even image-shaped content must not introduce token estimation
            # into the existing embeddings selection path.
            "messages": self._image_messages(),
        }
        original = copy.deepcopy(request_data)
        selected_manager = (
            self.primary_manager if is_primary else self.secondary_manager
        )
        other_manager = (
            self.secondary_manager if is_primary else self.primary_manager
        )

        result = await self.selector.select_variant(
            "/v1/embeddings",
            self.MODEL_NAME,
            request_data,
        )

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        selected_manager.ensure_engine.assert_awaited_once_with(
            self.MODEL_NAME,
            {"operation": "text_query", "context_size_required": 0},
        )
        selected_manager.ensure_local_tokenizer.assert_not_awaited()
        other_manager.ensure_engine.assert_not_awaited()
        other_manager.ensure_local_tokenizer.assert_not_awaited()
        self.client.estimate_tokens.assert_not_awaited()
        self.assertEqual(request_data, original)

        # Image-token settings are consumed by tokenizers, not by the
        # embeddings selection path.
        self.cfg.get_int.assert_not_called()

    async def test_primary_embeddings_do_not_estimate_image_tokens(self):
        await self._assert_embeddings_skip_estimation(is_primary=True)

    async def test_secondary_embeddings_do_not_estimate_image_tokens(self):
        await self._assert_embeddings_skip_estimation(is_primary=False)

    async def test_chat_uses_standalone_and_engine_estimates_without_modification(
        self,
    ):
        tokenizer = MagicMock(spec=StandaloneTokenizer)
        tokenizer.estimate_tokens = AsyncMock(return_value=7000)
        self.primary_manager.ensure_local_tokenizer.return_value = tokenizer

        request_data = {
            "model": self.MODEL_NAME,
            "messages": self._image_messages(),
        }
        original = copy.deepcopy(request_data)

        result = await self.selector.select_variant(
            "/v1/chat/completions",
            self.MODEL_NAME,
            request_data,
        )

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.primary_manager.ensure_local_tokenizer.assert_awaited_once_with(
            self.MODEL_NAME
        )
        tokenizer.estimate_tokens.assert_awaited_once_with(request_data)
        self.client.estimate_tokens.assert_awaited_once_with(request_data)

        # Estimates already include image allowances. ModelSelector must use
        # them directly rather than adding another image allowance itself.
        self.assertEqual(
            self.primary_manager.ensure_engine.await_args_list,
            [
                unittest.mock.call(
                    self.MODEL_NAME,
                    {
                        "operation": "text_query",
                        "context_size_required": 7000,
                    },
                ),
                unittest.mock.call(
                    self.MODEL_NAME,
                    {
                        "operation": "text_query",
                        "context_size_required": 9000,
                    },
                ),
            ],
        )
        self.secondary_manager.ensure_engine.assert_not_awaited()
        self.assertEqual(request_data, original)

    async def test_chat_without_standalone_tokenizer_uses_engine_estimate(self):
        request_data = {
            "model": self.MODEL_NAME,
            "messages": self._image_messages(),
        }
        original = copy.deepcopy(request_data)

        result = await self.selector.select_variant(
            "/v1/chat/completions",
            self.MODEL_NAME,
            request_data,
        )

        self.assertEqual(result, (self.client, self.IDLE_TIMEOUT))
        self.primary_manager.ensure_local_tokenizer.assert_awaited_once_with(
            self.MODEL_NAME
        )
        self.client.estimate_tokens.assert_awaited_once_with(request_data)
        self.assertEqual(
            self.primary_manager.ensure_engine.await_args_list,
            [
                unittest.mock.call(
                    self.MODEL_NAME,
                    {
                        "operation": "text_query",
                        "context_size_required": 0,
                    },
                ),
                unittest.mock.call(
                    self.MODEL_NAME,
                    {
                        "operation": "text_query",
                        "context_size_required": 9000,
                    },
                ),
            ],
        )
        self.secondary_manager.ensure_engine.assert_not_awaited()
        self.assertEqual(request_data, original)


if __name__ == "__main__":
    unittest.main()
