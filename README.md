# Evaluated Agentic RAG — Intelligent Document QA & Evaluation Platform

![RAG Evaluation & CI](https://github.com/durgeshmishra18/agentic-rag-eval/actions/workflows/rag-eval.yml/badge.svg)

Full-stack, multi-user **Corrective Agentic RAG** platform built with **FastAPI**, **LangGraph**, **Qdrant** (dense BGE + BM25 sparse + native RRF), optional **Cross-Encoder reranking**, **deterministic claim-level citation verification**, **SQLAlchemy** (`SQLite` / `PostgreSQL`), **JWT authentication**, **OpenTelemetry**, and a **React + TypeScript + Vite + Tailwind CSS + Recharts** web application.

## Key Capabilities

- **Hybrid Retrieval + Reranking:** Named Qdrant vectors (`dense`: `BAAI/bge-small-en-v1.5`, 384d, Cosine; `sparse`: `Qdrant/bm25`, IDF) fused via native `Prefetch` + `FusionQuery(RRF)`, plus optional `BAAI/bge-reranker-base` cross-encoder reranking.
- **Explicit LangGraph `StateGraph`:** 7 nodes (`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, `refuse`) with parallel multi-hop sub-query decomposition, CRAG query rewriting capped at `max_retries=2`, calibrated refusal, and **real-time SSE node streaming** (`POST /v1/query/stream`).
- **Deterministic Claim-Level Verification:** Zero-LLM 3-tier verifier checking every atomic claim against verbatim chunk text (`exact_substring` = 1.0, `normalized_substring` = 0.98, `fuzzy_match` >= 0.85, else `rejected`).
- **Multi-User Security & Persistence:** bcrypt password hashing, HS256 JWT auth, rate limiting, SQLAlchemy 2.0 relational storage (collections, documents, conversations, persisted traces, manual feedback, ablation experiments), and strict `owner_id` filtering on both SQL and Qdrant vectors.
- **Extended Document Ingestion:** Supports `.pdf`, `.md`, `.markdown`, `.txt`, and `.docx` with sanitized filenames, magic-byte checks, configurable chunk size/overlap, duplicate content-hash alerts, error tracking, safe reprocessing, and indexed chunk inspection.
- **React Web Application (`frontend/`):**
  - Landing Page, Login & Registration
  - Dashboard (KPIs, health, latest retrieval benchmark, recent queries/uploads)
  - Document & Collection Management (upload, chunk config, error inspection, reprocess, chunk modal)
  - AI Chat Interface (streaming traces, verified vs rejected claim cards, expandable source passages, manual ratings)
  - Agent Execution Traces Inspector (visual LangGraph pipeline, timings, rewrites, token/cost table)
  - RAG Experimentation Lab (run & persist real ablation benchmarks with comparative Recharts visualizations)
  - Evaluation & Analytics Dashboard (automated vs manual metrics clearly separated)
- **Multi-Provider LLM Abstraction:** Uniform `BaseLLMClient` supporting `gemini`, `groq`, `openai`, and `ollama` via environment variables (no hardcoded keys).

## Repository Layout

```text
agentic-rag-eval/
├── src/
│   ├── api/            # main.py, auth.py, rate_limit.py, dependencies.py, routes/, schemas/
│   ├── db/             # database.py, models.py (SQLAlchemy 2.0: SQLite/PostgreSQL)
│   ├── ingestion/      # parser.py (PDF/MD/TXT/DOCX), chunker.py, embeddings.py, qdrant_store.py, document_service.py
│   ├── retrieval/      # hybrid_retriever.py, reranker.py, filters.py, models.py
│   ├── agent/          # state.py, graph.py (run + run_stream), nodes.py, routing.py, grading.py, rewriting.py, generation.py, verification.py
│   ├── llm/            # base.py, factory.py, gemini.py, groq.py, openai.py, ollama.py
│   ├── observability/  # tracing.py, logging.py, cost_tracker.py, metrics.py
│   └── config.py       # Pydantic BaseSettings
├── frontend/           # React + TypeScript + Vite + Tailwind CSS v4 + Recharts + Vitest
├── docs/               # TECHNICAL_REPORT.md, DIAGRAMS.md, API_REFERENCE.md, WINDOWS_SETUP.md
├── evals/              # golden_v1.jsonl (150), smoke_v1.jsonl (25), metrics/, benchmark_ablation.py
├── tests/              # unit/ (auth, isolation, docs, agent, API), integration/ (FastEmbed + Qdrant)
├── data/documents/     # Built-in 4 Markdown docs + 1 PDF evaluation corpus
├── scripts/            # ingest.py, evaluate.py, benchmark.py
├── docker-compose.yml  # qdrant + api + frontend (+ optional phoenix profile)
└── Dockerfile
```

## Quick Start

### Option A: Local Development (Recommended for 8 GB RAM Laptops)

See [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md) for Windows PowerShell commands.

```bash
# 1. Backend
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
# Edit .env: set GEMINI_API_KEY (or GROQ_API_KEY / OPENAI_API_KEY), JWT_SECRET_KEY,
# and optionally QDRANT_MODE=path, RERANKER_ENABLED=false, OTEL_ENABLED=false
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. API Swagger docs: `http://localhost:8000/docs`.

### Option B: Docker Compose (Full Stack)

```bash
cp .env.example .env
# Edit .env with your LLM API key and a strong JWT_SECRET_KEY
docker compose up --build

# Optional Arize Phoenix tracing UI (http://localhost:6006)
docker compose --profile observability up --build
```

Services: Frontend (`http://localhost:5173`), FastAPI (`http://localhost:8000`), Qdrant (`http://localhost:6333`).

## Testing, Linting & Evaluation

```bash
# Backend lint + unit + deterministic eval gates
ruff check src evals tests scripts
pytest tests/unit evals/test_rag_pipeline.py -v

# Real FastEmbed + Qdrant hybrid integration test
pytest tests/integration -v -m integration

# Frontend unit tests + TypeScript production build
cd frontend && npm test && npm run build

# CLI retrieval ablation benchmark
python scripts/benchmark.py --dataset evals/datasets/golden_v1.jsonl --docs-dir data/documents

# Live LLM evaluation gate (requires LLM API key or local Ollama)
python scripts/evaluate.py --dataset evals/datasets/smoke_v1.jsonl --docs-dir data/documents --deepeval
```

## Verified Retrieval Benchmark (`golden_v1.jsonl`, 120 answerable queries, Top-5)

Executed live on Qdrant `:memory:` with FastEmbed (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25`):

| Arm | Hit@5 | Recall@5 | Precision@5 | MRR@5 | NDCG@5 | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.9833 | 0.9833 | 0.4867 | 0.9625 | 0.9673 | 8.0 | 11.6 |
| `sparse_only` | 0.9833 | 0.9792 | 0.4433 | 0.9339 | 0.9419 | 0.4 | 0.5 |
| `hybrid_rrf` | **0.9917** | **0.9917** | **0.4967** | **0.9625** | **0.9688** | 8.9 | **11.4** |

## Documentation

- [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) — 20-section final-year Computer Engineering technical report.
- [`docs/DIAGRAMS.md`](docs/DIAGRAMS.md) — Mermaid architecture, agent state machine, ER, sequence, DFD, and deployment diagrams.
- [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) — Complete REST & SSE endpoint documentation.
- [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md) — Windows 11 PowerShell setup tuned for low-RAM laptops.
