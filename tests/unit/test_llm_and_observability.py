"""Unit tests for LLM providers, structured output retries, logging, tracing, and cost tracking."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from src.config import Settings
from src.llm.base import (
    LLMConfigurationError,
    LLMMessage,
    LLMStructuredOutputError,
    extract_json_payload,
)
from src.llm.factory import create_llm_client
from src.llm.gemini import GeminiLLMClient, _resolve_refs
from src.observability.cost_tracker import QueryCostAccumulator, estimate_cost_usd
from src.observability.logging import JsonFormatter, request_id_var
from src.observability.metrics import ServiceMetrics


class _TinySchema(BaseModel):
    answer: str
    score: float


def test_extract_json_payload_handles_fences_and_prose() -> None:
    fenced = 'Sure!\n```json\n{"answer": "ok", "score": 0.9}\n```\nHope that helps.'
    assert json.loads(extract_json_payload(fenced)) == {"answer": "ok", "score": 0.9}


def test_factory_validates_missing_keys_and_unsupported_provider() -> None:
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        create_llm_client(Settings(llm_provider="gemini", gemini_api_key=None))
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_llm_client(Settings(llm_provider="groq", groq_api_key=None))
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        create_llm_client(Settings(llm_provider="openai", openai_api_key=None))
    # Ollama requires no API key
    client = create_llm_client(Settings(llm_provider="ollama", llm_model="llama3.2"))
    assert client.provider == "ollama"
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
        create_llm_client(Settings(llm_provider="gemini"), provider="anthropic")


def test_gemini_resolve_refs_strips_unsupported_keys() -> None:
    nested = {
        "$defs": {
            "Item": {
                "type": "object",
                "title": "Item",
                "additionalProperties": False,
                "properties": {"name": {"type": "string", "default": ""}},
            }
        },
        "type": "object",
        "properties": {"items": {"type": "array", "items": {"$ref": "#/$defs/Item"}}},
    }
    resolved = _resolve_refs(nested)
    assert "$defs" not in resolved
    assert "$ref" not in json.dumps(resolved)
    assert "additionalProperties" not in json.dumps(resolved)


@pytest.mark.asyncio
async def test_gemini_client_structured_output_via_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"answer": "verified", "score": 0.95}'}]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 25,
                    "totalTokenCount": 125,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = GeminiLLMClient(api_key="test-key", http_client=http_client)
        resp = await client.generate_structured(
            [LLMMessage(role="user", content="test")],
            _TinySchema,
        )
        assert resp.parsed == _TinySchema(answer="verified", score=0.95)
        assert resp.usage.total_tokens == 125
        assert resp.usage.estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_openai_groq_ollama_clients_via_mock_transport() -> None:
    def oai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer": "oai", "score": 0.8}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        )

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert "format" in body
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"answer": "local", "score": 0.7}'},
                "prompt_eval_count": 30,
                "eval_count": 10,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(oai_handler)) as hc:
        groq = create_llm_client(
            Settings(llm_provider="groq", groq_api_key="k", llm_model="llama-3.3-70b-versatile"),
            http_client=hc,
        )
        r = await groq.generate_structured([LLMMessage(role="user", content="hi")], _TinySchema)
        assert r.parsed is not None and r.parsed.answer == "oai"

    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as hc:
        ollama = create_llm_client(
            Settings(llm_provider="ollama", llm_model="llama3.2"),
            http_client=hc,
        )
        r = await ollama.generate_structured([LLMMessage(role="user", content="hi")], _TinySchema)
        assert r.parsed is not None and r.parsed.answer == "local"
        assert r.usage.estimated_cost_usd == 0.0


@pytest.mark.asyncio
async def test_structured_output_raises_after_bounded_retries(fake_llm_factory=None) -> None:
    from tests.conftest import ScriptedFakeLLM

    bad_llm = ScriptedFakeLLM(lambda schema, msgs, attempt: "not valid json at all")
    bad_llm.max_retries = 1
    with pytest.raises(LLMStructuredOutputError):
        await bad_llm.generate_structured([LLMMessage(role="user", content="x")], _TinySchema)
    assert len(bad_llm.calls) == 2


def test_cost_tracker_metrics_and_json_logging() -> None:
    assert estimate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert estimate_cost_usd("llama3.2", 5000, 1000) == 0.0

    acc = QueryCostAccumulator()
    acc.record(
        step="route",
        model="gemini-2.5-flash",
        provider="gemini",
        prompt_tokens=200,
        completion_tokens=50,
        latency_ms=42.5,
    )
    summary = acc.to_dict()
    assert summary["total_tokens"] == 250
    assert summary["llm_calls"] == 1

    m = ServiceMetrics()
    m.record_query(latency_ms=100.0, retrieval_latency_ms=20.0, verified_claims=2, prompt_tokens=100)
    m.record_query(latency_ms=300.0, retrieval_latency_ms=40.0, refused=True, rewrite_count=2)
    snap = m.snapshot()
    assert snap["queries"]["total"] == 2
    assert snap["queries"]["refusal_rate"] == 0.5
    assert snap["latency_ms"]["query_p50"] == 200.0

    import logging

    token = request_id_var.set("req_1234")
    try:
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
        parsed = json.loads(JsonFormatter().format(record))
        assert parsed["request_id"] == "req_1234"
        assert parsed["message"] == "hello"
    finally:
        request_id_var.reset(token)
