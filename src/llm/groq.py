"""Groq LLM provider adapter (OpenAI-compatible endpoint)."""

from __future__ import annotations

import httpx

from src.llm.openai import OpenAILLMClient


class GroqLLMClient(OpenAILLMClient):
    """Async client for Groq Cloud OpenAI-compatible Chat Completions API."""

    provider = "groq"

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        temperature: float = 0.0,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        max_output_tokens: int = 2048,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_output_tokens=max_output_tokens,
            http_client=http_client,
        )
