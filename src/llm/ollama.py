"""Ollama local LLM provider adapter using `/api/chat` with native JSON schema format."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from src.llm.base import BaseLLMClient, LLMError, LLMMessage, LLMResponse, LLMUsage


class OllamaLLMClient(BaseLLMClient):
    """Async client for local or remote Ollama `/api/chat` servers."""

    provider = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        *,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        max_output_tokens: int = 2048,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_output_tokens=max_output_tokens,
        )
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._owns_client = http_client is None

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
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_output_tokens,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema

        url = f"{self.base_url}/api/chat"
        start = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama HTTP error: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code >= 400:
            raise LLMError(f"Ollama API error {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count", 0))
        completion_tokens = int(data.get("eval_count", 0))

        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            usage=LLMUsage.from_counts(self.model, prompt_tokens, completion_tokens),
            latency_ms=latency_ms,
            raw=data,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
