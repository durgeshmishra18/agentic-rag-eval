---
title: Observability, LLM Providers, and SRE Runbook
category: operations
version: 1.1
---

# Observability, LLM Providers, and SRE Runbook

## Multi-Provider LLM Abstraction

All LLM calls pass through `BaseLLMClient` (`src/llm/base.py`), which enforces Pydantic v2 structured outputs, async timeouts (`LLM_TIMEOUT_SECONDS=45.0`), and bounded exponential backoff retries (`LLM_MAX_RETRIES=2`). Supported providers selected via `LLM_PROVIDER` and `LLM_MODEL` are:

- `gemini`: Uses the Gemini REST `generateContent` API with `responseMimeType: application/json` and resolved `responseSchema` (requires `GEMINI_API_KEY`).
- `groq`: Uses Groq Cloud's OpenAI-compatible `/chat/completions` endpoint (requires `GROQ_API_KEY`).
- `openai`: Uses OpenAI `/chat/completions` or any compatible endpoint via `OPENAI_BASE_URL` (requires `OPENAI_API_KEY`).
- `ollama`: Uses local Ollama `/api/chat` with native JSON schema `format` (configured via `OLLAMA_BASE_URL`, default `http://localhost:11434`).

## OpenTelemetry Tracing and Arize Phoenix

When `OTEL_ENABLED=true`, the service configures a global OpenTelemetry `TracerProvider` emitting spans for ingestion (`ingestion.index_document`), retrieval (`retrieval.retrieve`), the top-level query (`agentic_rag.query`), and every LangGraph node (`agent.route`, `agent.retrieve`, `agent.grade`, `agent.rewrite`, `agent.generate`, `agent.verify`).

To export traces to an OTLP collector, set `OTEL_EXPORTER_OTLP_ENDPOINT`. To visualize traces in Arize Phoenix, start Docker Compose with `--profile observability` and set `PHOENIX_ENABLED=true` with `PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006/v1/traces`.

## Structured JSON Logging and Correlation

When `LOG_JSON=true`, every log line is emitted as single-line JSON containing `timestamp`, `level`, `logger`, `message`, `request_id` (propagated via `X-Request-ID`), and OpenTelemetry `trace_id` / `span_id` whenever an active span exists.

## Cost and Latency Budgets

`QueryCostAccumulator` tracks per-step prompt tokens, completion tokens, latency, and estimated USD cost across every LLM call inside a query. Default CI evaluation budgets are:

- `EVAL_MAX_AVG_LATENCY_MS=8000`
- `EVAL_MAX_P95_LATENCY_MS=15000`
- `EVAL_MAX_TOKENS_PER_QUERY=6000`
- `EVAL_MIN_CITATION_ACCURACY=0.90`
- `EVAL_MIN_REFUSAL_F1=0.80`

## API Error Handling

- `400 Bad Request`: Unsupported file extension, empty filename, or upload exceeding `MAX_UPLOAD_MB` (default `25` MB).
- `404 Not Found`: Deleting a `doc_id` that does not exist in Qdrant.
- `502 Bad Gateway`: Upstream LLM provider returned an HTTP error, invalid JSON after retries, or timed out.
- `503 Service Unavailable`: Required provider API key is missing or `LLM_PROVIDER` is misconfigured.

## Metrics Endpoint

`GET /metrics` exposes thread-safe runtime aggregates including total queries, error count, refusal rate, rewrite count, multi-hop count, verified vs rejected claim counts, query and retrieval latency percentiles (`avg`, `p50`, `p95`), total tokens, estimated USD cost, and ingested document/chunk totals.
