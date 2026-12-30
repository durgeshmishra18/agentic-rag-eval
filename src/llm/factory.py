"""Factory for instantiating the configured LLM provider client."""

from __future__ import annotations

import httpx

from src.config import LLMProviderName, Settings, get_settings
from src.llm.base import BaseLLMClient, LLMConfigurationError
from src.llm.gemini import GeminiLLMClient
from src.llm.groq import GroqLLMClient
from src.llm.ollama import OllamaLLMClient
from src.llm.openai import OpenAILLMClient


def create_llm_client(
    settings: Settings | None = None,
    *,
    provider: LLMProviderName | str | None = None,
    model: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> BaseLLMClient:
    """Create a configured BaseLLMClient from Settings or explicit overrides."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.llm_provider).lower().strip()
    chosen_model = model or cfg.llm_model

    common = {
        "temperature": cfg.llm_temperature,
        "timeout_seconds": cfg.llm_timeout_seconds,
        "max_retries": cfg.llm_max_retries,
        "max_output_tokens": cfg.llm_max_output_tokens,
        "http_client": http_client,
    }

    if chosen_provider == "gemini":
        return GeminiLLMClient(
            model=chosen_model,
            api_key=cfg.gemini_api_key,
            **common,
        )
    if chosen_provider == "groq":
        return GroqLLMClient(
            model=chosen_model,
            api_key=cfg.groq_api_key,
            **common,
        )
    if chosen_provider == "openai":
        return OpenAILLMClient(
            model=chosen_model,
            api_key=cfg.openai_api_key,
            base_url=cfg.openai_base_url,
            **common,
        )
    if chosen_provider == "ollama":
        return OllamaLLMClient(
            model=chosen_model,
            base_url=cfg.ollama_base_url,
            **common,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER={chosen_provider!r}. "
        "Expected one of: gemini, groq, openai, ollama."
    )
