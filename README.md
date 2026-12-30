# Evaluated Agentic RAG Service

![RAG Evaluation & CI](https://github.com/durgeshmishra18/agentic-rag-eval/actions/workflows/rag-eval.yml/badge.svg)

Production-grade, self-correcting RAG microservice over PDF and Markdown technical documents built with **FastAPI**, **Qdrant** (dense + BM25 sparse + native RRF), **Cross-Encoder reranking**, **LangGraph**, **deterministic claim-level citation verification**, **OpenTelemetry**, and **evaluation-driven CI/CD**.

## Key Capabilities

- **Hybrid Retrieval + Reranking:** Named Qdrant vectors (`dense`: `BAAI/bge-small-en-v1.5`, 384 dims, Cosine; `sparse`: `Qdrant/bm25` with `models.Modifier.IDF`) fused with native `Prefetch` (limit 25 each) + `FusionQuery(fusion=models.Fusion.RRF)`, followed by lazy-loaded singleton `BAAI/bge-reranker-base` cross-encoder reranking (`top_k=5`, ONNX CPU or `sentence-transformers` CUDA).
- **Explicit LangGraph `StateGraph`:** Typed `AgentState` coordinating 7 nodes (`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, `refuse`) with multi-hop sub-query decomposition (`asyncio.gather` + deduplication), Corrective RAG query rewriting capped at `max_retries=2`, and calibrated refusal.
- **Deterministic Claim-Level Citation Verification:** Zero-LLM 3-tier verifier mapping every atomic factual claim to a retrieved `chunk_id` and verified `exact_quote` (`exact_substring` = 1.0, `normalized_substring` = 0.98, `fuzzy_match` >= 0.85, else rejected).
- **Multi-Provider LLM Abstraction:** `BaseLLMClient` (`src/llm/base.py`) supporting `gemini`, `groq`, `openai`, and `ollama` via `LLM_PROVIDER` / `LLM_MODEL` with strict Pydantic v2 structured outputs, timeouts, and bounded retries.
- **Evaluation-Driven CI/CD:** Schema-validated `golden_v1.jsonl` (150 queries) and `smoke_v1.jsonl` (25 queries), deterministic Citation Quote Accuracy, Refusal P/R/F1, Token/Latency budget metrics, 4-arm ablation benchmark (`dense_only`, `sparse_only`, `hybrid_rrf`, `hybrid_rrf_rerank`), optional DeepEval integration, and GitHub Actions workflow.
- **Observability:** OpenTelemetry tracing spans (optional Arize Phoenix profile), structured JSON logs with `request_id`/`trace_id`/`span_id` correlation, per-step token/cost accounting, and `GET /metrics`.

## Repository Layout

```text
agentic-rag-eval/
├── src/
│   ├── api/            # main.py, routes/, schemas/, dependencies.py
│   ├── ingestion/      # parser.py, chunker.py, embeddings.py, qdrant_store.py, document_service.py
│   ├── retrieval/      # hybrid_retriever.py, reranker.py, filters.py, models.py
│   ├── agent/          # state.py, graph.py, nodes.py, routing.py, grading.py, rewriting.py, generation.py, verification.py
│   ├── llm/            # base.py, factory.py, gemini.py, groq.py, openai.py, ollama.py
│   ├── observability/  # tracing.py, logging.py, cost_tracker.py, metrics.py
│   └── config.py       # Pydantic BaseSettings
├── evals/
│   ├── datasets/       # golden_v1.jsonl (150), smoke_v1.jsonl (25), dataset_schema.json
│   ├── metrics/        # citation_accuracy.py, refusal_metrics.py, budget_metrics.py
│   ├── test_rag_pipeline.py
│   ├── benchmark_ablation.py
│   └── generate_dataset.py
├── tests/              # unit/, integration/
├── data/documents/     # 4 technical Markdown docs + 1 multi-page PDF guide
├── scripts/            # ingest.py, evaluate.py, benchmark.py
├── .github/workflows/rag-eval.yml
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
└── DEVELOPMENT_PROGRESS.md
```

## Quick Start

### 1. Local Python Setup

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev,eval]"
cp .env.example .env
# Set LLM_PROVIDER, LLM_MODEL, and the corresponding API key (or use Ollama locally)
```

### 2. Run with Docker Compose

```bash
# Qdrant + FastAPI service
docker compose up --build

# Include optional Arize Phoenix tracing UI (http://localhost:6006)
docker compose --profile observability up --build
```

### 3. Ingest Documents

```bash
python scripts/ingest.py data/documents --tags core,architecture
```

Or via HTTP API:

```bash
curl -X POST http://localhost:8000/v1/documents/ingest \
  -F "file=@data/documents/qdrant_hybrid_search.md" \
  -F "tags=retrieval,qdrant"
```

### 4. Query the Agentic RAG API

```bash
# Direct hybrid retrieval + reranking
curl -X POST http://localhost:8000/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "Prefetch RRF limit and BM25 modifier", "mode": "hybrid", "top_k": 5}'

# Full self-correcting LangGraph RAG with deterministic citation verification
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Which dense embedding model and sparse modifier does Qdrant use?", "include_trace": true}'
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health, Qdrant connectivity, collection stats, LLM & reranker config |
| `GET` | `/metrics` | Runtime query counts, refusal rate, claim pass rate, latency percentiles, tokens & cost |
| `POST` | `/v1/documents/ingest` | Multipart upload for `.pdf`, `.md`, `.markdown` documents (idempotent re-ingest) |
| `GET` | `/v1/documents` | List all indexed documents and chunk counts |
| `DELETE` | `/v1/documents/{doc_id}` | Delete all chunks for a document |
| `POST` | `/v1/retrieve` | Direct `hybrid` / `dense` / `sparse` retrieval with optional reranking and metadata filters |
| `POST` | `/v1/query` | Full LangGraph agentic RAG query with verified citations, trace steps, and usage breakdown |

## Testing, Evaluation & Benchmarking

```bash
# Lint
ruff check src evals tests scripts

# Unit tests + deterministic eval gates
pytest tests/unit evals/test_rag_pipeline.py -v --cov=src

# Real FastEmbed + Qdrant hybrid integration test (downloads ONNX models on first run)
pytest tests/integration -v -m integration

# Retrieval ablation benchmark (dense_only vs sparse_only vs hybrid_rrf vs hybrid_rrf_rerank)
python scripts/benchmark.py --dataset evals/datasets/smoke_v1.jsonl --docs-dir data/documents

# Full live evaluation gate (requires LLM API key or local Ollama)
python scripts/evaluate.py --dataset evals/datasets/smoke_v1.jsonl --docs-dir data/documents --deepeval
```

## Environment Variables

See [`.env.example`](.env.example) for all configuration options covering LLM providers, Qdrant modes (`http`, `memory`, `path`), FastEmbed models, reranker backend/device, LangGraph retry caps, citation verification thresholds, OpenTelemetry/Phoenix, and CI evaluation budgets.
