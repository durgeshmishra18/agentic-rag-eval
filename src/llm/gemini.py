"""Google Gemini LLM provider using the official REST API via httpx."""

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


def _strip_unsupported_gemini_schema_keys(node: Any) -> Any:
    """Gemini responseSchema rejects certain JSON Schema keys like additionalProperties/$defs."""
    if isinstance(node, list):
        return [_strip_unsupported_gemini_schema_keys(item) for item in node]
    if isinstance(node, dict):
        return {
            k: _strip_unsupported_gemini_schema_keys(v)
            for k, v in node.items()
            if k not in {"additionalProperties", "$schema", "title", "default"}
        }
    return node


def _resolve_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline JSON Schema $defs references so Gemini responseSchema accepts nested models."""
    defs = schema.get("$defs", {})

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = str(node["$ref"]).rsplit("/", 1)[-1]
                if ref_name in defs:
                    return _walk(dict(defs[ref_name]))
            return {k: _walk(v) for k, v in node.items() if k != "$defs"}
        return node

    return _strip_unsupported_gemini_schema_keys(_walk(schema))


class GeminiLLMClient(BaseLLMClient):
    """Async client for Gemini `generateContent` endpoint."""

    provider = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        temperature: float = 0.0,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        max_output_tokens: int = 2048,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini."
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

    async def _call_provider(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_output_tokens: int,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> LLMResponse[Any]:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content})
            else:
                role = "model" if msg.role == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if json_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = _resolve_refs(json_schema)

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{self.base_url}/models/{self.model}:generateContent"
        start = time.perf_counter()
        try:
            resp = await self._client.post(
                url,
                params={"key": self.api_key},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini HTTP error: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        if resp.status_code >= 400:
            raise LLMError(f"Gemini API error {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini returned no candidates: {data}")

        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts)

        usage_meta = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_meta.get("promptTokenCount", 0))
        completion_tokens = int(usage_meta.get("candidatesTokenCount", 0))
        total_tokens = int(usage_meta.get("totalTokenCount", prompt_tokens + completion_tokens))

        return LLMResponse(
            content=text,
            provider=self.provider,
            model=self.model,
            usage=LLMUsage.from_counts(self.model, prompt_tokens, completion_tokens, total_tokens),
            latency_ms=latency_ms,
            raw=data,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
