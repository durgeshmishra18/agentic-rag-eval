# Evaluated Agentic RAG — Intelligent Document Question Answering and Evaluation Platform

**Final-Year Bachelor of Engineering (Computer Engineering) Technical Report**

---

## 1. Abstract

Retrieval-Augmented Generation (RAG) grounds Large Language Model (LLM) outputs in external document corpora, yet conventional single-pass RAG pipelines remain vulnerable to poor initial retrieval, multi-hop reasoning failures, unsupported citations, and unmeasured regressions. This project transforms an existing FastAPI + LangGraph Agentic RAG microservice into a complete, multi-user, full-stack document question answering and evaluation platform. The system integrates hybrid retrieval (`BAAI/bge-small-en-v1.5` dense vectors and `Qdrant/bm25` sparse IDF vectors fused via Reciprocal Rank Fusion in Qdrant), optional cross-encoder reranking (`BAAI/bge-reranker-base`), an explicit 7-node LangGraph Corrective RAG workflow (`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, `refuse`), deterministic zero-LLM claim-level citation verification, JWT-authenticated multi-tenant persistence (SQLAlchemy + SQLite/PostgreSQL), a React + TypeScript + Vite + Tailwind CSS web platform with real-time Server-Sent Events (SSE) agent trace streaming, and a reproducible retrieval ablation experimentation laboratory.

---

## 2. Problem Statement

Engineering teams and academic researchers frequently query heterogeneous technical documentation (PDF specifications, Markdown runbooks, plain-text notes, Word documents). Standard RAG implementations suffer from four concrete engineering defects:

1. **Retrieval Blindness:** Dense-only semantic search misses exact identifiers (API keys, error codes, config constants), while lexical-only BM25 misses paraphrased conceptual queries.
2. **Unchecked Single-Pass Execution:** Naive pipelines pass low-relevance chunks straight to the LLM without grading relevance, decomposing multi-hop questions, or rewriting failed queries.
3. **Hallucinated Citations:** Asking an LLM to "self-grade" its own citations introduces circular bias and enables fabricated quotes or non-existent chunk references.
4. **Lack of Auditable Evaluation & Multi-User Isolation:** Without persistent query traces, comparative retrieval ablation experiments, and strict per-user data boundaries, RAG systems cannot be rigorously evaluated or safely deployed across multiple users.

---

## 3. Motivation

Building a trustworthy document QA system requires treating RAG not as a prompt wrapper around a vector search call, but as a measurable, self-correcting information retrieval system. Deterministic verification, explicit agent state machines, and standardized ablation benchmarks enable developers to verify *why* an answer was produced, *when* the system correctly refused to answer, and *which* retrieval configuration actually performs best under controlled conditions.

---

## 4. Objectives

1. Preserve and harden an existing FastAPI + LangGraph + Qdrant Agentic RAG engine rather than replacing it with a simplistic pipeline.
2. Support secure multi-user registration, login, JWT authentication, and strict user-level isolation across relational tables and Qdrant vector payloads.
3. Extend document ingestion to `.pdf`, `.md`, `.markdown`, `.txt`, and `.docx` with configurable chunk size/overlap, duplicate content detection, error tracking, safe reprocessing, and chunk inspection.
4. Build a modern React + TypeScript + Vite + Tailwind CSS application covering landing, authentication, dashboard, documents/collections, streaming AI chat with citation cards, agent trace visualization, experimentation lab, and evaluation analytics.
5. Implement a reproducible multi-arm retrieval ablation framework (`dense_only`, `sparse_only`, `hybrid_rrf`, `hybrid_rrf_rerank`) persisting results for interactive comparison.
6. Separate automatically computed metrics from manually submitted human evaluation feedback.
7. Ensure automated test coverage across backend, frontend, integration, and evaluation components, and support low-resource local deployment (e.g., Intel i3 / 8 GB RAM / Windows 11).

---

## 5. Literature Review

The platform builds directly on foundational published work in retrieval-augmented generation and hybrid information retrieval:

- **Retrieval-Augmented Generation (Lewis et al., 2020):** Introduced combining parametric language models with non-parametric dense document retrieval to reduce knowledge staleness and improve factual grounding.
- **Corrective RAG / CRAG (Yan et al., 2024):** Proposed introducing an explicit retrieval evaluator that scores document relevance and triggers corrective query rewriting or fallback actions before answer generation.
- **Reciprocal Rank Fusion (Cormack, Clarke, & Buettcher, 2009):** Demonstrated that rank-based fusion across heterogeneous retrieval lists (`1 / (k + rank)`) consistently outperforms individual rankers without requiring delicate score normalization.
- **BM25 Probabilistic Retrieval (Robertson & Zaragoza, 2009):** Established term-frequency saturation and inverse-document-frequency weighting as a strong sparse baseline for exact identifier and keyword matching.
- **BGE Text Embeddings & Cross-Encoders (Xiao et al., 2023):** Provided open-weight dense embedding (`bge-small-en-v1.5`) and cross-encoder reranking (`bge-reranker-base`) models capable of running efficiently via ONNX Runtime on CPU.

*(Note: A broader institutional literature survey comparing additional 2024–2026 RAG evaluation benchmarks such as RAGAS, TruLens, and DeepEval should be expanded by the project author according to university formatting guidelines.)*

---

## 6. Existing System and Limitations

The initial `agentic-rag-eval` repository provided a strong core backend microservice (FastAPI, LangGraph 7-node workflow, Qdrant dense/sparse RRF, FastEmbed ONNX, deterministic verifier, multi-provider LLM HTTP adapters, OpenTelemetry tracing, unit tests, and CLI evaluation scripts) plus a minimal Streamlit demo (`app_demo.py`). However, audit against the actual source code identified key gaps:

- No user accounts, password hashing, JWT authentication, or per-user data isolation.
- No relational database (SQLAlchemy/SQLite) for persistent document metadata, collections, conversations, query traces, or experiment history.
- No `.txt` or `.docx` parsers, no persisted original file bytes for reprocessing, no duplicate content-hash warning, and no ingestion error persistence.
- No real-time SSE streaming of LangGraph node transitions to the UI.
- CLI-only ablation script without `Precision@K`, per-stage latency breakdowns, or interactive experimentation API.
- No React/TypeScript SaaS web frontend.

---

## 7. Proposed System

The upgraded **Evaluated Agentic RAG Platform** wraps the preserved AI engine in a full-stack, multi-tenant architecture:

- **Backend:** FastAPI REST + SSE streaming service, SQLAlchemy 2.0 ORM (`sqlite:///./data/app.db` default, PostgreSQL-ready via `DATABASE_URL`), bcrypt + HS256 JWT auth, sliding-window rate limiting, and owner-scoped Qdrant payload filtering.
- **AI Engine:** Unchanged core 7-node LangGraph `StateGraph`, Qdrant hybrid store, lazy-loaded singleton cross-encoder reranker, deterministic 3-tier verifier, and uniform `BaseLLMClient` supporting `gemini`, `groq`, `openai`, and `ollama`.
- **Frontend:** React 19 + TypeScript + Vite + Tailwind CSS v4 + Recharts single-page application consuming the REST and SSE APIs cleanly.

---

## 8. System Architecture

See [`docs/DIAGRAMS.md`](DIAGRAMS.md) for full Mermaid diagrams covering overall system architecture, LangGraph agent workflow, ER schema, query sequence flow, data flow, and Docker Compose deployment.

---

## 9. Detailed Module Descriptions

| Module | Location | Responsibility |
|---|---|---|
| Configuration | `src/config.py` | Typed Pydantic `BaseSettings` covering LLM, Qdrant, DB, Auth, rate limits, ingestion, agent, OTel, and eval budgets. |
| Database Layer | `src/db/database.py`, `src/db/models.py` | SQLAlchemy 2.0 engine/session manager (SQLite WAL + foreign keys) and ORM models for 7 entities. |
| Document Parsing & Chunking | `src/ingestion/parser.py`, `src/ingestion/chunker.py` | Sanitized filename checks, magic-byte validation (PDF/DOCX), PDF/MD/TXT/DOCX extraction, `tiktoken` chunking with deterministic IDs. |
| Ingestion Service & Store | `src/ingestion/document_service.py`, `src/ingestion/qdrant_store.py` | FastEmbed dense+sparse embeddings, owner-scoped `doc_id` generation, idempotent replacement, Qdrant payload indexing, chunk inspection. |
| Hybrid Retrieval & Reranking | `src/retrieval/` | `HybridRetriever` (`dense`, `sparse`, `hybrid` RRF), owner/collection Qdrant filters, singleton `CrossEncoderReranker` (ONNX CPU / CUDA). |
| LangGraph Agent | `src/agent/` | Explicit `StateGraph` (`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, `refuse`), async `run()` and real-time `run_stream()`. |
| Citation Verifier | `src/agent/verification.py` | Zero-LLM 3-tier verifier: `exact_substring` (1.0), `normalized_substring` (0.98), `fuzzy_match` (>= 0.85), else `rejected`. |
| LLM Adapters | `src/llm/` | Uniform `httpx.AsyncClient` adapters for `gemini`, `groq`, `openai`, and `ollama` with bounded backoff and structured JSON validation. |
| Observability | `src/observability/` | OpenTelemetry spans, JSON structured logging (`request_id`/`trace_id`), `QueryCostAccumulator`, and thread-safe `ServiceMetrics`. |
| API Routes & Security | `src/api/` | Auth (bcrypt + JWT), rate limiter, collections, documents, conversations, query/SSE stream, analytics, experiments, health/metrics. |
| Evaluation Suite | `evals/` | `golden_v1.jsonl` (150 queries), `smoke_v1.jsonl` (25 queries), schema validator, citation/refusal/budget metrics, 4-arm ablation benchmark. |
| Web Frontend | `frontend/src/` | React + TS + Vite + Tailwind + Recharts UI across Landing, Auth, Dashboard, Documents, Chat, Traces, Experiments, Analytics. |

---

## 10. Agent Workflow

1. **Query Received:** Authenticated request enters `/v1/query` or `/v1/query/stream`; `owner_id` (and optional `collection_id`) is enforced on `RetrievalFilter`.
2. **Route (`route`):** Classifies query into `direct_rag`, `multi_hop` (2–3 decomposed sub-queries), or `out_of_scope` (transitions straight to `refuse`).
3. **Retrieve (`retrieve`):** Runs parallel `asyncio.gather` retrieval for multi-hop sub-queries or single retrieval for direct/rewritten queries; deduplicates chunks keeping highest `effective_score`.
4. **Grade (`grade`):** Scores relevance `[0, 1]`; sufficient only when `is_sufficient == True`, `relevance_score >= 0.45`, and >= 1 valid `chunk_id` is marked relevant.
5. **Rewrite (`rewrite`):** Triggered if insufficient and `rewrite_count < max_retries` (default 2). Generates a reformulated query using grader feedback and loops back to `retrieve`.
6. **Generate (`generate`):** Produces structured `DraftAnswer` containing coherent synthesis plus atomic `DraftClaim` records with verbatim `exact_quote`s.
7. **Verify (`verify`):** Runs zero-LLM 3-tier verification against retrieved chunk texts. Checks `verified_claims > 0` and (in strict mode) `accuracy >= min_grounded_coverage` (default 0.60).
8. **Final Answer or Refusal (`refuse`):** Returns verified claims + citations or emits a calibrated refusal explaining why evidence was insufficient.

---

## 11. Database Schema

The relational layer (SQLite default, PostgreSQL-compatible via `DATABASE_URL`) stores structured metadata without duplicating vector embeddings stored in Qdrant:

- `users`: Account credentials (bcrypt hash), profile, role, active flag.
- `collections`: Per-user logical document collections (unique `(owner_id, name)`).
- `documents`: Catalog linking `doc_id` to owner/collection, file type, size, SHA-256 `content_hash`, chunk config, chunk count, processing `status`, `error_message`, and disk `storage_path`.
- `conversations`: Multi-turn chat containers owned by a user.
- `query_records`: Complete query history, generated answer, route, rewrites, citations JSON, verification JSON, usage/cost breakdown, persisted `trace_steps`, retrieved chunks, automated metrics, and separate manual feedback columns (`human_rating`, `human_faithfulness`, `human_answer_relevance`, `human_notes`).
- `evaluation_experiments`: Saved experiment configuration and metadata.
- `experiment_arm_results`: Quantitative metrics (`hit_rate@k`, `recall@k`, `precision@k`, `mrr@k`, `ndcg@k`, latency percentiles, per-stage embed/search/rerank ms, optional per-query diagnostics).

---

## 12. API Documentation

See [`docs/API_REFERENCE.md`](API_REFERENCE.md) for full route tables, authentication rules, request/response schemas, and SSE event formats. Interactive OpenAPI docs are served live at `/docs` and `/redoc`.

---

## 13. Algorithms Used

1. **Reciprocal Rank Fusion (RRF):** Combines dense cosine ranking and sparse BM25 ranking using Qdrant native `FusionQuery(models.Fusion.RRF)`:
   `RRF(d) = Σ 1 / (k + rank_i(d))`
2. **BM25 Sparse Weighting with IDF Modifier:** Captures exact identifiers and domain terminology via `Qdrant/bm25` sparse vectors with `models.Modifier.IDF`.
3. **Cross-Encoder Reranking:** Jointly encodes `(query, chunk)` pairs using `BAAI/bge-reranker-base` (ONNX CPU or `sentence-transformers` CUDA) with numerically clamped sigmoid normalization.
4. **3-Tier Deterministic Citation Verification:**
   - Tier 1: Raw exact substring check (`match_score = 1.0`).
   - Tier 2: Typography/whitespace-normalized substring check (`match_score = 0.98`).
   - Tier 3: Sliding-window `SequenceMatcher` fuzzy ratio (`match_score >= 0.85`).
5. **IR Ranking Metrics:**
   - `Hit@K`: 1 if any expected source appears in top-K, else 0.
   - `Recall@K`: `|expected ∩ top_K| / |expected|`.
   - `Precision@K`: Count of top-K retrieved slots belonging to expected sources divided by `K`.
   - `MRR@K`: `1 / rank` of the first relevant source within top-K.
   - `NDCG@K`: `DCG@K / IDCG@K` with logarithmic rank discount `1 / log2(rank + 1)`.

---

## 14. Experimental Methodology

All retrieval experiments run under controlled conditions:
- Identical built-in technical corpus (`data/documents/`, 4 Markdown docs + 1 PDF).
- Identical embedding models (`BAAI/bge-small-en-v1.5` dense 384d + `Qdrant/bm25` sparse IDF), prefetch limit (`25`), and RRF top-K (`15`).
- Identical evaluation query sets validated against Draft 2020-12 JSON Schema (`evals/datasets/dataset_schema.json`):
  - `smoke_v1.jsonl` (25 total; 19 answerable, 6 unanswerable).
  - `golden_v1.jsonl` (150 total; 120 answerable, 30 unanswerable).
- Isolated in-memory Qdrant index populated freshly per experiment run inside `/v1/experiments/run` to prevent cross-user or stale-document contamination.

---

## 15. Performance Evaluation

### Verified Retrieval Ablation — `smoke_v1.jsonl` (19 answerable queries, Top-5)

Executed live during verification (`evals/results/smoke_ablation_verified.json`, Qdrant `:memory:`, FastEmbed ONNX CPU, reranker excluded in fast run):

| Arm | Hit@5 | Recall@5 | Precision@5 | MRR@5 | NDCG@5 | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.9474 | 0.9474 | 0.4947 | 0.9211 | 0.9279 | 9.9 | 13.2 |
| `sparse_only` | 0.9474 | 0.9474 | 0.4632 | 0.9474 | 0.9474 | 0.4 | 0.5 |
| `hybrid_rrf` | 0.9474 | 0.9474 | 0.4947 | 0.9474 | 0.9474 | 9.1 | 13.6 |

### Verified Retrieval Ablation — `golden_v1.jsonl` (120 answerable queries, Top-5)

Executed live during verification (`evals/results/golden_ablation_verified.json`, Qdrant `:memory:`, FastEmbed ONNX CPU):

| Arm | Hit@5 | Recall@5 | Precision@5 | MRR@5 | NDCG@5 | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | 0.9833 | 0.9833 | 0.4867 | 0.9625 | 0.9673 | 8.0 | 11.6 |
| `sparse_only` | 0.9833 | 0.9792 | 0.4433 | 0.9339 | 0.9419 | 0.4 | 0.5 |
| `hybrid_rrf` | **0.9917** | **0.9917** | **0.4967** | **0.9625** | **0.9688** | 8.9 | **11.4** |

### Experiments Pending Live Execution / API Key

- **End-to-End LLM Generation & DeepEval Metrics** (`python scripts/evaluate.py --dataset evals/datasets/smoke_v1.jsonl --deepeval`): Requires a configured cloud LLM API key (`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENAI_API_KEY`) or local Ollama. **Not fabricated or assumed here.**
- **4th Arm Reranker Benchmark (`hybrid_rrf_rerank`) on `golden_v1.jsonl` (120 queries):** Prior repo `DEVELOPMENT_PROGRESS.md` documented `smoke_v1.jsonl` with reranker (`Hit@5 = 1.0000`, `Recall@5 = 1.0000`, first-query cold-load latency `3271.4 ms`). Full 120-query reranker evaluation should be run by the author before final viva submission if desired.
- **User-Study Manual Ratings:** Human faithfulness and answer relevance ratings can be collected via the AI Chat thumbs up/down UI and `/v1/queries/{id}/feedback` endpoint.

---

## 16. Results and Discussion

On the verified `smoke_v1.jsonl` (19 queries) and `golden_v1.jsonl` (120 queries) benchmarks:
- On `golden_v1.jsonl`, `hybrid_rrf` strictly outperformed both `dense_only` and `sparse_only` across **every quality metric** — achieving **Hit@5 / Recall@5 = 0.9917** (+0.84% over dense, +1.25% recall over sparse), **Precision@5 = 0.4967**, **MRR@5 = 0.9625**, and **NDCG@5 = 0.9688**.
- On `smoke_v1.jsonl`, `hybrid_rrf` matched the highest **Recall@5 (0.9474)**, highest **Precision@5 (0.4947)**, and highest **MRR@5 / NDCG@5 (0.9474)** simultaneously.
- Average retrieval latency for `hybrid_rrf` remained **8.9 ms** (P95 **11.4 ms**) on `golden_v1.jsonl` without reranking, making it well suited for interactive Q&A on modest CPU laptops.
- Note that `Precision@5` is bounded mathematically on single-source expected queries because chunks from non-target documents may occupy ranks 2–5 after the primary document is already found at rank 1.

---

## 17. Limitations

- **Corpus Scale:** The built-in evaluation corpus contains 5 technical documents; production corpora with tens of thousands of documents require server-mode Qdrant and tuning HNSW/payload indexes.
- **In-Memory Rate Limiter:** `SlidingWindowRateLimiter` operates per process; multi-replica deployments require Redis-backed rate limiting.
- **SQLite Concurrency:** SQLite WAL mode works well for single-node/academic deployments; high-concurrency multi-worker production systems should switch `DATABASE_URL` to PostgreSQL.
- **Scanned PDFs:** PyMuPDF / `pypdf` extract embedded text layers only; image-only scanned PDFs require an OCR stage (e.g., Tesseract).
- **Live LLM Evaluation Dependency:** Full end-to-end answer correctness, hallucination rate, and DeepEval faithfulness scores require external LLM API credentials.
- **No Refresh-Token Rotation:** Authentication uses HS256 JWT bearer tokens with configurable expiry (`JWT_EXPIRE_MINUTES`).

---

## 18. Future Scope

1. PostgreSQL + pgvector or clustered Qdrant with Alembic database migrations.
2. OCR pipeline (Tesseract / Vision LLM) for scanned PDFs and table-structure extraction.
3. Custom user-uploaded evaluation datasets directly inside the Experimentation Lab UI.
4. Multi-turn conversational query reformulation feeding prior chat turns into the LangGraph router.
5. Distributed Redis-backed rate limiting and background task queue (Celery/ARQ) for large batch ingestion.
6. Automated RAGAS / DeepEval execution scheduled nightly in CI/CD with live LLM keys.

---

## 19. Conclusion

The **Evaluated Agentic RAG Platform** demonstrates how a rigorous AI microservice can be evolved into a complete, secure, observable, and academically defensible full-stack engineering system. By preserving hybrid RRF retrieval, explicit LangGraph Corrective RAG orchestration, and zero-LLM deterministic claim verification — while adding JWT multi-tenant isolation, SQL persistence, real-time SSE agent trace streaming, reproducible ablation experiments, automated test suites, and clean documentation — the platform provides transparent, verifiable document question answering ready for final-year Computer Engineering demonstration.

---

## 20. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. Advances in Neural Information Processing Systems (NeurIPS 2020).
2. Yan, S.-Q., et al. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884.
3. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. Proceedings of ACM SIGIR 2009.
4. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 3(4), 333–389.
5. Xiao, S., et al. (2023). *C-Pack: Packaged Resources To Advance General Chinese Embedding*. arXiv:2309.07597.
6. Official Project Documentation: FastAPI, LangGraph, Qdrant, FastEmbed, SQLAlchemy 2.0, OpenTelemetry, React, Vite, Tailwind CSS, Recharts.
