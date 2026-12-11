import asyncio
import json
import os
from typing import List

from .standalone_tokenizer import StandaloneTokenizer
from .utils import count_openai_request_images, parse_openai_request_content


class LlamaStandaloneTokenizer(StandaloneTokenizer):
    def __init__(
        self,
        add_tokens_per_message: int,
        add_tokens: int,
        binary_path: str,
        args: List[str],
        fallback_max_tokens: int,
        default_image_tokens: int,
    ):
        super().__init__()
        self._add_tokens_per_message = add_tokens_per_message
        self._add_tokens = add_tokens
        self._binary_path = binary_path
        self._args = args
        self._fallback_max_tokens = fallback_max_tokens
        self._default_image_tokens = default_image_tokens
        self.logger.debug(
            f"Initialized LlamaStandaloneTokenizer with binary_path: {self._binary_path}"
        )

    async def estimate_tokens(self, request_data: dict) -> int:
        """
        Estimate context requirements using the standalone llama.cpp tokenizer.

        Explicit response limits take priority over the configured fallback.
        Each image_url content item adds the configured fixed image allowance,
        including when external tokenization fails. The request is not modified.
        """
        image_count = count_openai_request_images(request_data)
        image_tokens = image_count * self._default_image_tokens

        def estimated_total(
            token_count: int,
            max_tokens: int,
            message_count: int = 0,
            extra_tokens: int = 0,
        ) -> int:
            total_tokens = (
                token_count
                + max_tokens
                + message_count * self._add_tokens_per_message
                + extra_tokens
                + image_tokens
            )
            self.logger.debug(
                f"Token estimation: prompt={token_count}, max_tokens={max_tokens}, "
                f"message_count={message_count}, "
                f"extra_per_message={self._add_tokens_per_message}, "
                f"extra={extra_tokens}, "
                f"image_count={image_count}, image_tokens={image_tokens}, "
                f"total={total_tokens}"
            )
            return total_tokens

        try:
            _, prompt, max_tokens, message_count = parse_openai_request_content(
                request_data,
                fallback_max_tokens=self._fallback_max_tokens,
            )
        except Exception as e:
            self.logger.error(f"Error parsing request_data: {e}")
            return estimated_total(0, 1)

        workdir = os.path.dirname(os.path.abspath(self._binary_path))
        try:
            self.logger.info(
                f"Running process: {self._binary_path} with args: {self._args}"
            )
            process = await asyncio.subprocess.create_subprocess_exec(
                self._binary_path,
                *self._args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
            )
            stdout, stderr = await process.communicate(input=prompt.encode("utf-8"))

            if stderr:
                stderr_str = stderr.decode("utf-8", errors="replace").strip()
                if stderr_str:
                    self.logger.warning(f"Tokenizer stderr: {stderr_str}")

            stdout_str = stdout.decode("utf-8", errors="replace").strip()

            # Extract the final token array from surrounding tokenizer output.
            start_idx = stdout_str.rfind("[")
            if start_idx == -1:
                self.logger.error("No '[' found in tokenizer output")
                return estimated_total(0, max_tokens)
            stdout_str = stdout_str[start_idx:]

            end_idx = stdout_str.find("]")
            if end_idx == -1:
                self.logger.error("No ']' found in tokenizer output")
                return estimated_total(0, max_tokens)
            stdout_str = stdout_str[: end_idx + 1]

            try:
                tokens_array = json.loads(stdout_str)
                if not isinstance(tokens_array, list):
                    self.logger.error(f"Tokenizer output is not a list: {stdout_str}")
                    return estimated_total(0, max_tokens)
                token_count = len(tokens_array)
                self.logger.debug(
                    f"Tokenizer returned {token_count} tokens for {message_count} messages"
                )
            except json.JSONDecodeError as e:
                self.logger.error(
                    f"Failed to parse tokenizer output as JSON: {e}, output: {stdout_str}"
                )
                return estimated_total(0, max_tokens)
        except Exception as e:
            self.logger.error(f"Error running tokenizer process: {e}")
            return estimated_total(0, max_tokens)

        return estimated_total(
            token_count,
            max_tokens,
            message_count=message_count,
            extra_tokens=self._add_tokens,
        )
