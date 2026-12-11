# engine/llamacpp_engine_client.py

import sys
import aiohttp
import asyncio
from .engine_client import EngineClient
from .utils import count_openai_request_images, parse_openai_request_content


class LlamaCppEngineClient(EngineClient):
    """
    Concrete implementation of EngineClient for llama.cpp engines.
    """

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        health_check_timeout: float,
        fallback_max_tokens: int,
        default_image_tokens: int,
    ):
        """
        Initialize the llama.cpp engine client.

        Args:
            session: Session used for HTTP communication.
            base_url: Base URL for the llama.cpp server.
            health_check_timeout: Health check timeout in seconds.
            fallback_max_tokens: Response token allowance for context-size
                estimation and completion requests when both request response
                limits are absent or null.
            default_image_tokens: Fixed context-size allowance per image.
        """
        super().__init__()
        self._health_check_timeout = health_check_timeout
        self._fallback_max_tokens = fallback_max_tokens
        self._default_image_tokens = default_image_tokens
        self._session = session
        self._base_url = base_url.rstrip("/")
        self._request_task = None
        self.logger.debug(f"Initialized LlamaCppEngine with base_url: {self._base_url}")

    async def estimate_tokens(self, request_data: dict) -> int:
        """
        Estimate context requirements, including response and image allowances.

        Explicit response limits take priority over the configured fallback.
        Each image_url content item adds the configured fixed image allowance,
        including when external tokenization fails. The request is not modified.
        """
        image_count = count_openai_request_images(request_data)
        image_tokens = image_count * self._default_image_tokens

        def estimated_total(token_count: int, max_tokens: int) -> int:
            total_tokens = token_count + max_tokens + image_tokens
            self.logger.debug(
                f"Token estimation: prompt={token_count}, max_tokens={max_tokens}, "
                f"image_count={image_count}, image_tokens={image_tokens}, "
                f"total={total_tokens}"
            )
            return total_tokens

        try:
            content_type, prompt, max_tokens, _ = parse_openai_request_content(
                request_data,
                fallback_max_tokens=self._fallback_max_tokens,
            )
        except Exception as e:
            self.logger.error(f"Error parsing request_data: {e}")
            return estimated_total(0, 1)

        if content_type == "messages":
            messages = request_data.get("messages")
            try:
                async with self._session.post(
                    f"{self._base_url}/apply-template",
                    json={"messages": messages},
                    headers={"Content-Type": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=60.0),
                ) as response:
                    if response.status != 200:
                        self.logger.error(
                            f"/apply-template returned status {response.status}"
                        )
                        return estimated_total(0, max_tokens)
                    template_result = await response.json()
            except Exception as e:
                self.logger.error(f"Error calling /apply-template: {e}")
                return estimated_total(0, max_tokens)

            if not isinstance(template_result, dict):
                self.logger.error("Invalid /apply-template response: expected an object")
                return estimated_total(0, max_tokens)

            prompt = template_result.get("prompt")
            if prompt is None:
                self.logger.error("No prompt field in /apply-template response")
                return estimated_total(0, max_tokens)
        else:
            self.logger.warning(
                "Trying to estimate token-count for unsupported request type or content"
            )

        try:
            async with self._session.post(
                f"{self._base_url}/tokenize",
                json={"content": prompt},
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=60.0),
            ) as response:
                if response.status != 200:
                    self.logger.error(f"/tokenize returned status {response.status}")
                    return estimated_total(0, max_tokens)
                tokenize_result = await response.json()
        except Exception as e:
            self.logger.error(f"Error calling /tokenize: {e}")
            return estimated_total(0, max_tokens)

        if not isinstance(tokenize_result, dict):
            self.logger.error("Invalid /tokenize response: expected an object")
            return estimated_total(0, max_tokens)

        tokens = tokenize_result.get("tokens")
        if not isinstance(tokens, list):
            self.logger.error("No tokens field (or not a list) in /tokenize response")
            return estimated_total(0, max_tokens)

        return estimated_total(len(tokens), max_tokens)

    async def forward_request(
        self, path: str, request_data: dict
    ) -> aiohttp.ClientResponse:
        """
        Forward a request to the llama.cpp server.

        For completion endpoints, supply max_completion_tokens from the selected
        variant's fallback when both response limits are absent or null.
        Explicit limits, including zero, are preserved. Embedding requests and
        the original request dictionary are not modified.

        Returns:
            ClientResponse that the caller must release after use.
        """
        forwarded_data = request_data
        if (
            path in ("/v1/chat/completions", "/v1/completions")
            and request_data.get("max_tokens") is None
            and request_data.get("max_completion_tokens") is None
        ):
            forwarded_data = request_data.copy()
            forwarded_data["max_completion_tokens"] = self._fallback_max_tokens

        full_url = f"{self._base_url}{path}"
        self.logger.debug(f"Forwarding request to {full_url}")
        self._request_task = asyncio.create_task(
            self._session.post(
                full_url,
                json=forwarded_data,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=sys.maxsize),
            )
        )
        return await self._request_task

    def terminate_request(self) -> None:
        """Terminate the currently running request."""
        if self._request_task is not None:
            self._request_task.cancel()

    async def check_health(self) -> bool:
        """Return True if the llama.cpp /health endpoint reports success."""
        health_url = f"{self._base_url}/health"
        try:
            async with self._session.get(
                health_url,
                timeout=aiohttp.ClientTimeout(total=self._health_check_timeout),
            ) as response:
                if response.status == 200:
                    self.logger.debug(f"Health check passed for {self._base_url}")
                    return True

                self.logger.debug(
                    f"Health check failed with status {response.status} "
                    f"for {self._base_url}"
                )
                return False
        except asyncio.TimeoutError:
            self.logger.warning(f"Health check timeout for {self._base_url}")
            return False
        except aiohttp.ClientError as e:
            self.logger.warning(
                f"Health check connection error for {self._base_url}: {e}"
            )
            return False
        except Exception as e:
            self.logger.error(
                f"Unexpected error during health check for {self._base_url}: {e}"
            )
            return False
