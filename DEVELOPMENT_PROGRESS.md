# Development Progress — Evaluated Agentic RAG Service

## Completed Milestones

- [x] **Project Scaffolding & Config:** Created modular repository layout (`src/`, `evals/`, `tests/`, `data/`, `scripts/`, `.github/workflows/`), `pyproject.toml`, `.env.example`, `.gitignore`, and centralized Pydantic `BaseSettings` (`src/config.py`).
- [x] **LLM Provider Abstraction:** Implemented `BaseLLMClient` with async timeouts, bounded exponential backoff retries, JSON fence extraction, Pydantic v2 structured output validation/retry, and adapters for `gemini`, `groq`, `openai`, and `ollama` (`src/llm/`).
- [x] **Observability Layer:** Implemented structured JSON logging with `request_id`/`trace_id`/`span_id` correlation, OpenTelemetry `TracerProvider` setup with optional OTLP HTTP & Arize Phoenix export, per-step token/cost accounting (`QueryCostAccumulator`), and thread-safe `ServiceMetrics` percentiles (`src/observability/`).
- [x] **Document Ingestion & Hybrid Qdrant Store:** Built PyMuPDF (+ `pypdf` fallback) PDF parser, heading/code-fence-preserving Markdown parser, `tiktoken` (`cl100k_base`) token-aware chunker with deterministic `chunk_id`s, lazy-loaded FastEmbed provider (`BAAI/bge-small-en-v1.5` 384d + `Qdrant/bm25` IDF), `QdrantHybridStore` with native `Prefetch` + `FusionQuery(RRF)`, and `DocumentIngestionService` with idempotent replacement.
- [x] **Hybrid Retrieval & Cross-Encoder Reranking:** Built `HybridRetriever` supporting `hybrid`/`dense`/`sparse` modes, Qdrant payload filters, and singleton lazy-loaded `CrossEncoderReranker` (`BAAI/bge-reranker-base` via FastEmbed ONNX CPU or `sentence-transformers` CUDA) with sigmoid normalization.
- [x] **LangGraph Agentic RAG & Deterministic Verification:** Built explicit 7-node `StateGraph` (`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, `refuse`) with parallel multi-hop sub-query retrieval, CRAG rewriting capped at `max_retries=2`, calibrated refusal, and 3-tier zero-LLM claim-level citation verification (`exact_substring`, `normalized_substring`, `fuzzy_match`).
- [x] **FastAPI Service, CLI Scripts & Docker:** Implemented `/health`, `/metrics`, `/v1/documents/ingest`, `/v1/documents`, `/v1/documents/{doc_id}`, `/v1/retrieve`, `/v1/query`, CLI scripts (`ingest.py`, `evaluate.py`, `benchmark.py`), multi-stage non-root `Dockerfile`, and `docker-compose.yml` with optional Arize Phoenix profile.
- [x] **Evaluation Suite & CI/CD:** Created 4 Markdown docs + 1 generated 3-page PDF in `data/documents/`, Draft 2020-12 JSON Schema, 150-query `golden_v1.jsonl`, 25-query stratified `smoke_v1.jsonl`, deterministic citation/refusal/budget metrics, 4-arm ablation benchmark, optional DeepEval suite, and `.github/workflows/rag-eval.yml`.
- [x] **Testing & Verification:** Written unit tests covering parser/chunker, Qdrant schema/RRF/filters/reranker, deterministic verifier, LLM providers/retries/observability, LangGraph workflows (happy path, out-of-scope, multi-hop, CRAG rewrite recovery, hard retry cap, strict citation refusal), FastAPI lifecycle, and real FastEmbed integration test.

## Architecture Decisions

1. **Zero-SDK-Churn LLM HTTP Adapters:** Implemented `gemini`, `openai`, `groq`, and `ollama` directly over `httpx.AsyncClient` inside `BaseLLMClient` so structured JSON schema enforcement, timeouts, retries, and token accounting remain uniform and lightweight without SDK version conflicts.
2. **FastEmbed ONNX Default for Cross-Encoder Reranking:** FastEmbed 0.10.0 natively supports `BAAI/bge-reranker-base` on CPU via ONNX Runtime, keeping container images lean and cold starts fast; `sentence-transformers` is supported seamlessly as an optional backend when running on CUDA/MPS.
3. **Deterministic UUID5 Point IDs & Doc Replacement:** String `chunk_id`s map deterministically to UUID5 Qdrant point IDs; `doc_id` hashes the normalized source path so re-ingestion atomically replaces prior chunks without duplicates.
4. **Strict Zero-LLM Citation Verification:** Verifying `chunk_id` presence and 3-tier substring/fuzzy matching deterministically eliminates hallucinated citations and removes "LLM grading its own citations" bias.

## Verified Results

- **Ruff (`ruff check src evals tests scripts`):** `All checks passed!`
- **Pytest (`tests/unit evals/test_rag_pipeline.py --cov=src`):** **31 passed**, **88% coverage**
- **Real FastEmbed Integration (`tests/integration/test_real_fastembed_hybrid.py`):** **1 passed** (4.43s)
- **Docker Compose Validation (`docker compose config --quiet`):** Passed
- **Retrieval Ablation — `golden_v1.jsonl` (120 answerable queries, Qdrant `:memory:`, FastEmbed):**

| Arm | Hit@5 | Recall@5 | MRR@5 | NDCG@5 | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.9833 | 0.9833 | 0.9625 | 0.9673 | 6.5 | 9.1 |
| `sparse_only` | 0.9833 | 0.9792 | 0.9339 | 0.9419 | 0.3 | 0.5 |
| `hybrid_rrf` | **0.9917** | **0.9917** | **0.9625** | **0.9688** | 7.4 | 9.9 |

- **Retrieval Ablation — `smoke_v1.jsonl` (19 answerable queries, incl. `BAAI/bge-reranker-base` ONNX CPU):**

| Arm | Hit@5 | Recall@5 | MRR@5 | NDCG@5 | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.9474 | 0.9474 | 0.9211 | 0.9279 | 7.3 | 9.9 |
| `sparse_only` | 0.9474 | 0.9474 | 0.9474 | 0.9474 | 0.4 | 0.5 |
| `hybrid_rrf` | 0.9474 | 0.9474 | 0.9474 | 0.9474 | 7.2 | 9.7 |
| `hybrid_rrf_rerank` | **1.0000** | **1.0000** | 0.9123 | 0.9348 | 3271.4* | 2155.7 |

*\*First query includes lazy singleton model load time of `BAAI/bge-reranker-base`.*

