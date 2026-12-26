"""OpenAI-compatible asynchronous client with explicit transient retry policy."""

import asyncio
import os
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from ..types import LLMClient


class OpenAILLMClient:
    def __init__(
        self,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        load_dotenv()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("缺少 LLM_API_KEY。请在项目根目录 .env 中配置，或设置同名环境变量。")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.timeout_sec = timeout_sec
        self.max_retries = max(0, max_retries)
        if client is None:
            options: dict[str, Any] = {
                "api_key": api_key,
                "timeout": timeout_sec,
                "max_retries": 0,
            }
            base_url = os.getenv("LLM_BASE_URL", "").strip()
            if base_url:
                options["base_url"] = base_url
            client = AsyncOpenAI(**options)
        self.client = client

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout_sec,
        }
        if tools is not None:
            request["tools"] = tools
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.chat.completions.create(**request)
                return response.model_dump()
            except (RateLimitError, APITimeoutError, APIConnectionError):
                if attempt >= self.max_retries:
                    raise
            except APIStatusError as exc:
                if exc.status_code < 500 or attempt >= self.max_retries:
                    raise
            await asyncio.sleep(0.5 * (2 ** attempt))
        raise RuntimeError("Unreachable retry state")
