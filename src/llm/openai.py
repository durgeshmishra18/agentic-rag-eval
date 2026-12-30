"""OpenAI (and OpenAI-compatible) LLM provider using Chat Completions API via httpx."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from src.llm.base import (
    BaseLLMClient,
    LLMConfigurationError,
    LLMError,
    LLMMessage,
    LLMResponse,
    LLMUsage,
)


class OpenAILLMClient(BaseLLMClient):
    """Async client for OpenAI-compatible `/chat/completions` endpoints."""

    provider = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        max_output_tokens: int = 2048,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise LLMConfigurationError(
                f"{self.provider.upper()}_API_KEY is required when LLM_PROVIDER={self.provider}."
            )
        super().__init__(
            model=model,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_output_tokens=max_output_tokens,
        )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._owns_client = http_client is None

    def _build_response_format(
        self,
        json_schema: dict[str, Any] | None,
        schema_name: str | None,
    ) -> dict[str, Any] | None:
        if json_schema is None:
            return None
        return {"type": "json_object"}

    async def _call_provider(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_output_tokens: int,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> LLMResponse[Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        response_format = self._build_response_format(json_schema, schema_name)
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        start = time.perf_counter()
        try:
            resp = await self._client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.provider} HTTP error: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code >= 400:
            raise LLMError(f"{self.provider} API error {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.provider} returned no choices: {data}")

        content = choices[0].get("message", {}).get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            usage=LLMUsage.from_counts(self.model, prompt_tokens, completion_tokens, total_tokens),
            latency_ms=latency_ms,
            raw=data,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
