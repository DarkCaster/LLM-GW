# engine/engine_manager.py
import aiohttp
import asyncio
import python_lua_helper
import os
import sys
import logger
from typing import Dict, Any
from .engine_client import EngineClient
from .llamacpp_engine_client import LlamaCppEngineClient
from .standalone_tokenizer import StandaloneTokenizer
from .llamacpp_standalone_tokenizer import LlamaStandaloneTokenizer
from .engine_process import EngineProcess


# NOTE: assumed that EngineManager's instance public methods run one at a time from external flow, so, we do not need to use asyncio.Lock
class EngineManager:
    """
    Coordinate engine lifecycle - stop old engines, start new ones, track state.
    """

    def __init__(
        self, suffix: str, session: aiohttp.ClientSession, cfg: python_lua_helper.PyLuaHelper
    ):
        """
        Initialize EngineManager.

        Args:
            session: aiohttp.ClientSession, session used
            cfg: PyLuaHelper configuration object
        """
        self._session = session
        self._cfg = cfg
        self._is_disposed = False
        # Engine state
        self._current_engine_process: EngineProcess | None = None
        self._current_engine_client: EngineClient | None = None
        self._current_model_name: str | None = None
        self._current_config: Dict[str, Any] | None = None
        self._current_engine_type: str | None = None
        self._current_idle_timeout: float = sys.float_info.max
        self.logger = logger.get_logger(f"{self.__class__.__name__}.{suffix}")
        self.logger.info("EngineManager initialized")

    def _check_model_configuration(
        self, model_name: str, required_config: dict
    ) -> bool:
        """
        Check that currently running model is suitable for selected configuration.

        Args:
            model_name: Name of the model to check
            required_config: Configuration dictionary (contents vary by engine type)

        Returns:
            True if engine for requested model is already loaded with suitable config
        """
        # No engine running
        if self._current_engine_client is None:
            return False
        # Different model
        if self._current_model_name != model_name:
            return False
        # Check engine-specific configuration
        if self._current_engine_type == "llama.cpp":
            return self._check_llamacpp_config(required_config)

        return False

    def _get_model_index(self, model_name: str, raise_if_not_found: bool) -> int:
        model_index = None
        for i in self._cfg.get_table_seq("models"):
            if self._cfg.get(f"models.{i}.name") == model_name:
                model_index = i
                break
        if model_index is None:
            if raise_if_not_found:
                raise ValueError(f"Model '{model_name}' not found in configuration")
            else:
                self.logger.error(
                    f"Model '{self._current_model_name}' not found in configuration"
                )
                return -1
        return model_index

    def _check_llamacpp_config(self, required_config: dict) -> bool:
        """
        Check if current llamacpp engine configuration matches requirements.

        Args:
            required_config: Required configuration dictionary

        Returns:
            True if current engine is llamacpp type (stub implementation)
        """
        if not self._current_config or not required_config:
            self.logger.info("No engine running")
            return False
        if required_config.get("operation", "unknown") == "text_query":
            # check if we can use currently loaded model
            if self._current_config.get("operation", "unknown") == "text_query":
                # check can we actually use currently loaded model configuration for text query
                context_required = required_config.get(
                    "context_size_required", sys.maxsize
                )
                # get variant index from current configuration (return false if no index)
                variant_index = self._current_config.get("variant_index")
                if variant_index is None:
                    self.logger.error("No variant index detected for running engine")
                    return False
                # get model index from cfg for current model name, return false if we cannot detect it
                model_index = self._get_model_index(self._current_model_name, False)
                if model_index < 0:
                    self.logger.error("Internal error!")
                    return False
                # get `context` value from cfg (with fallback 0), compare with context_required return false if context value is smaller
                current_context = self._cfg.get_int(
                    f"models.{model_index}.variants.{variant_index}.context", 0
                )
                if current_context < context_required:
                    # Reuse an undersized engine only if no variant offers
                    # a larger context. Otherwise, switch to a larger variant.
                    for i in self._cfg.get_table_seq(f"models.{model_index}.variants"):
                        variant_context = self._cfg.get_int(
                            f"models.{model_index}.variants.{i}.context", 0
                        )
                        if variant_context > current_context:
                            self.logger.info(
                                "Currently running engine context size is not sufficient for text query"
                            )
                            return False
                    self.logger.warning(
                        f"No variant for model '{self._current_model_name}' provides "
                        f"the required context size {context_required}. "
                        f"Using largest-context variant {variant_index} with "
                        f"context size {current_context}; the request may fail."
                    )
                # currently loaded model is suitable or is the best available fallback
                return True
            else:
                self.logger.info(
                    "Currently running engine is not suitable for 'text_query' operation"
                )
                return False
        # For any other case - currently loaded model is not suitable
        return False

    async def ensure_local_tokenizer(
        self, model_name: str
    ) -> StandaloneTokenizer | None:
        if self._is_disposed:
            raise RuntimeError("EngineManager is shutdown")
        # if we already running engine for the same model, local tokenizer is not needed
        if self._current_model_name == model_name:
            return None
        # if we running other model, we need to stop engine
        if self._current_model_name is not None:
            await self.stop_current_engine()
        # Find model in configuration
        model_index = self._get_model_index(model_name, True)
        # Get engine type for the model
        cfg_engine_type = self._cfg.get(f"models.{model_index}.engine")
        # NOTE: engine specifig setup here:
        if cfg_engine_type == "llama.cpp":
            # Do not use standalone tokenizer if not defined
            if self._cfg.get_type(f"models.{model_index}.tokenization") != "table":
                return None
            return LlamaStandaloneTokenizer(
                self._cfg.get_int(
                    f"models.{model_index}.tokenization.extra_tokens_per_message"
                ),
                self._cfg.get_int(f"models.{model_index}.tokenization.extra_tokens"),
                self._cfg.get(f"models.{model_index}.tokenization.binary"),
                self._cfg.get_list(f"models.{model_index}.tokenization.final_args"),
                fallback_max_tokens=self._cfg.get_int(
                    f"models.{model_index}.fallback_max_tokens"
                ),
                default_image_tokens=self._cfg.get_int(
                    f"models.{model_index}.default_image_tokens"
                ),
            )
        else:
            raise ValueError(f"Engine type '{cfg_engine_type}' not supported.")

    async def ensure_engine(
        self, model_name: str, required_config: dict
    ) -> tuple[EngineClient, float]:
        """
        Ensure the correct engine is running with the required configuration.

        Args:
            model_name: Name of the model to load
            required_config: Configuration dictionary with variant_index

        Returns:
            EngineClient instance for the running engine with proposed idle timeout

        Raises:
            ValueError: If model not found, engine type not supported, or config invalid
            TimeoutError: If engine fails to become ready
        """
        if self._is_disposed:
            raise RuntimeError("EngineManager is shutdown")
        # Check if current engine configuration is suitable
        if self._check_model_configuration(model_name, required_config):
            # Verify health
            if self._current_engine_client is not None:
                if await self._current_engine_client.check_health():
                    self.logger.debug(
                        f"Current engine for model '{model_name}' is already running and healthy"
                    )
                    return self._current_engine_client, self._current_idle_timeout
                else:
                    self.logger.info(
                        f"Current engine for model '{model_name}' failed health check"
                    )
        # Find model in configuration
        model_index = self._get_model_index(model_name, True)
        # Get engine type for the model
        cfg_engine_type = self._cfg.get(f"models.{model_index}.engine")
        # NOTE: engine specifig setup here:
        if cfg_engine_type == "llama.cpp":
            # Select the first suitable variant, tracking the largest context
            # as a fallback when none can satisfy the request.
            context_required = required_config.get("context_size_required", sys.maxsize)
            variant_index = None
            largest_variant_index = None
            largest_context = None
            for i in self._cfg.get_table_seq(f"models.{model_index}.variants"):
                variant_context = self._cfg.get_int(
                    f"models.{model_index}.variants.{i}.context", 0
                )
                if largest_context is None or variant_context > largest_context:
                    largest_variant_index = i
                    largest_context = variant_context
                if variant_context >= context_required:
                    variant_index = i
                    self.logger.info(
                        f"Selected variant {variant_index} with context size {variant_context}"
                    )
                    break
            if variant_index is None:
                variant_index = largest_variant_index
                self.logger.warning(
                    f"No variant for model '{model_name}' provides "
                    f"the required context size {context_required}. "
                    f"Using largest-context variant {variant_index} with "
                    f"context size {largest_context}; the request may fail."
                )
            # write variant index to required_config, it will be set as current config at engine start
            required_config["variant_index"] = variant_index
        else:
            raise ValueError(f"Engine type '{cfg_engine_type}' not supported.")
        # Stop and start selected engine
        self.logger.debug(f"Starting new engine for model '{model_name}'")
        await self.stop_current_engine()
        await self._start_new_engine(model_name, required_config, cfg_engine_type)
        return self._current_engine_client, self._current_idle_timeout

    async def stop_current_engine(self) -> None:
        """
        Stop the currently running engine.
        """
        try:
            if self._current_engine_process is not None:
                self.logger.info(
                    f"Stopping current engine for model '{self._current_model_name}'"
                )
                await self._current_engine_process.stop(timeout=15.0)
                self.logger.debug("Engine process stopped")
        except Exception as e:
            self.logger.error(f"Error stopping engine: {e}")
        # Clear current state
        self._current_engine_process = None
        self._current_engine_client = None
        self._current_model_name = None
        self._current_config = None
        self._current_engine_type = None
        self._current_idle_timeout = sys.float_info.max

    async def _start_new_engine(
        self, model_name: str, required_config: dict, engine_type: str
    ) -> None:
        """
        Start a new engine with the specified configuration.

        Args:
            model_name: Name of the model to load
            required_config: Configuration dictionary with variant_index
            engine_type: Type of engine ("llama.cpp", etc.)

        Raises:
            ValueError: If engine type not supported or configuration invalid
            TimeoutError: If engine fails to become ready
        """
        # NOTE: engine specifig startup here:
        engine_idle_timeout = sys.float_info.max
        if engine_type == "llama.cpp":
            # Find model in configuration
            model_index = self._get_model_index(model_name, True)
            # Extract variant_index from required_config
            variant_index = required_config.get("variant_index")
            if variant_index is None:
                raise ValueError("variant_index not specified in required_config")
            # Extract binary, args, and connect URL
            variant_key = f"models.{model_index}.variants.{variant_index}"
            binary = self._cfg.get(f"{variant_key}.binary")
            if not binary:
                raise ValueError(f"Binary path not found for variant {variant_index}")
            connect_url = self._cfg.get(f"{variant_key}.connect")
            if not connect_url:
                raise ValueError(f"Connect URL not found for variant {variant_index}")
            args = self._cfg.get_list(f"{variant_key}.args")
            self.logger.debug(
                f"Starting engine: binary={binary}, connect={connect_url}, "
                f"args count={len(args)}"
            )
            # Get timeouts
            engine_startup_timeout = self._cfg.get_float(
                f"{variant_key}.engine_startup_timeout"
            )
            health_check_timeout = self._cfg.get_float(
                f"{variant_key}.health_check_timeout"
            )
            engine_idle_timeout = self._cfg.get_float(
                f"{variant_key}.engine_idle_timeout"
            )
            # Create and start EngineProcess
            engine_client = LlamaCppEngineClient(
                self._session,
                connect_url,
                health_check_timeout,
                fallback_max_tokens=self._cfg.get_int(
                    f"{variant_key}.fallback_max_tokens"
                ),
                default_image_tokens=self._cfg.get_int(
                    f"{variant_key}.default_image_tokens"
                ),
            )
            workdir = os.path.dirname(os.path.abspath(binary))
            engine_process = EngineProcess(binary, args, workdir)
            await engine_process.start()
            # Wait for engine to become ready
            try:
                await self._wait_for_engine_ready(
                    engine_client, timeout=engine_startup_timeout
                )
            except Exception as e:
                # If engine fails to become ready, stop the process
                self.logger.error(f"Engine failed to become ready: {e}")
                await engine_process.stop()
                raise
        else:
            raise ValueError(f"Engine type '{engine_type}' not supported.")
        # Store engine state
        self._current_engine_process = engine_process
        self._current_engine_client = engine_client
        self._current_model_name = model_name
        self._current_config = required_config
        self._current_engine_type = engine_type
        self._current_idle_timeout = engine_idle_timeout
        self.logger.info(
            f"Engine started successfully for model '{model_name}', (PID: {engine_process.get_pid})"
        )

    async def _wait_for_engine_ready(
        self, engine_client: EngineClient, timeout: float
    ) -> None:
        """
        Wait for engine to become ready by polling health check.

        Args:
            engine_client: EngineClient to check health
            timeout: Maximum time to wait in seconds

        Returns:
            True if engine becomes ready

        Raises:
            TimeoutError: If engine doesn't become ready within timeout
        """
        if self._is_disposed:
            raise RuntimeError("Engine manager is shuting down")
        start_time = asyncio.get_event_loop().time()
        check_interval = 1.0
        self.logger.debug(f"Waiting for engine to become ready (timeout: {timeout}s)")
        while True:
            # Return now if we actively waited for healthcheck to complete when shutdown was triggered
            if self._is_disposed:
                raise RuntimeError("Engine manager is shuting down")
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed >= timeout:
                raise TimeoutError(
                    f"Engine did not become ready within {timeout} seconds"
                )
            # Check engine health
            try:
                if await engine_client.check_health():
                    self.logger.info(f"Engine became ready after {elapsed:.3f} seconds")
                    return
            except Exception as e:
                self.logger.debug(f"Health check error (will retry): {e}")
            # Log progress
            self.logger.debug(f"Waiting for engine to be ready... {elapsed:.3f} sec")
            # Wait before next check
            await asyncio.sleep(check_interval)

    async def shutdown(self) -> None:
        """
        Shutdown the engine manager and stop any running engines.
        """
        self.logger.info("Shutting down EngineManager")
        if self._is_disposed:
            self.logger.debug("EngineManager already shutdown")
            return
        self._is_disposed = True
        await self.stop_current_engine()
        self.logger.info("EngineManager shutdown complete")
