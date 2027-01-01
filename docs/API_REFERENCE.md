# REST & Streaming API Reference

Interactive OpenAPI documentation is automatically served at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

All endpoints under `/v1/*` (except `/v1/auth/register`, `/v1/auth/login`, and `/v1/system/config`) require a valid JWT Bearer token:

```http
Authorization: Bearer <access_token>
```

## Health, Observability & Config

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness check, Qdrant connectivity, collection point count, active LLM/reranker config. |
| `GET` | `/metrics` | Public | In-memory runtime percentiles, claim pass rate, token/cost totals. |
| `GET` | `/v1/system/config` | Public | Non-secret runtime configuration flags (never exposes API keys or secrets). |

## Authentication

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/v1/auth/register` | Public | Register a new user, hash password with bcrypt, create default `General` collection, return JWT. |
| `POST` | `/v1/auth/login` | Public | Verify credentials and issue HS256 JWT access token. |
| `GET` | `/v1/auth/me` | Bearer | Return authenticated user profile. |
| `POST` | `/v1/auth/logout` | Bearer | Stateless logout endpoint (client discards JWT). |

## Collections

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/v1/collections` | Bearer | List user-owned collections with document and chunk counts. |
| `POST` | `/v1/collections` | Bearer | Create a new collection. |
| `PATCH` | `/v1/collections/{collection_id}` | Bearer | Rename or update description of a user-owned collection. |
| `DELETE` | `/v1/collections/{collection_id}` | Bearer | Delete collection (documents remain indexed as unassigned). |

## Documents & Ingestion

| Method | Path | Auth | Description |
|---|---|---|---|
| `POST` | `/v1/documents/ingest` | Bearer | Multipart upload (`.pdf`, `.md`, `.markdown`, `.txt`, `.docx`). Accepts `collection_id`, `tags`, `chunk_size_tokens`, `chunk_overlap_tokens`. Validates extensions & magic bytes, flags duplicate content hashes, persists source bytes for reprocessing. |
| `GET` | `/v1/documents` | Bearer | List user-owned documents (`?collection_id=` optional filter), including `status` and `error_message`. |
| `GET` | `/v1/documents/{doc_id}/chunks` | Bearer | Return ordered indexed Qdrant chunks for inspection. |
| `POST` | `/v1/documents/{doc_id}/reprocess` | Bearer | Re-parse and re-index using stored original bytes and updated chunk parameters. |
| `DELETE` | `/v1/documents/{doc_id}` | Bearer | Delete document record, disk file, and all Qdrant vectors scoped to user. |

## Conversations, Retrieval & Agentic RAG

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/v1/conversations` | Bearer | List user conversations sorted by latest activity. |
| `POST` | `/v1/conversations` | Bearer | Create a new conversation container. |
| `GET` | `/v1/conversations/{conversation_id}` | Bearer | Fetch conversation metadata and full persisted query/trace messages. |
| `PATCH` | `/v1/conversations/{conversation_id}` | Bearer | Rename a conversation. |
| `DELETE` | `/v1/conversations/{conversation_id}` | Bearer | Delete conversation and cascade-delete its query history. |
| `POST` | `/v1/retrieve` | Bearer | Direct `hybrid` / `dense` / `sparse` retrieval scoped strictly to `owner_id`. |
| `POST` | `/v1/query` | Bearer | Execute full LangGraph pipeline, persist `QueryRecord`, return answer + verified citations + trace + usage. |
| `POST` | `/v1/query/stream` | Bearer | Server-Sent Events (SSE) stream emitting `meta`, live `node` updates, `final` payload, or `error`. |
| `GET` | `/v1/queries` | Bearer | List recent query history and traces (`?limit=50`). |
| `GET` | `/v1/queries/{query_id}` | Bearer | Retrieve full query trace, chunks, citations, and feedback. |
| `POST` | `/v1/queries/{query_id}/feedback` | Bearer | Submit manual evaluation (`human_rating`, `human_faithfulness`, `human_answer_relevance`, `human_notes`). |

## Analytics & Experimentation

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/v1/analytics/overview` | Bearer | User-scoped KPIs separating `automated_metrics` and `manual_metrics`, plus operational telemetry and time series. |
| `GET` | `/v1/experiments/datasets` | Bearer | List available JSONL evaluation datasets in `evals/datasets/`. |
| `GET` | `/v1/experiments` | Bearer | List user's saved ablation experiment runs. |
| `POST` | `/v1/experiments/run` | Bearer | Execute reproducible ablation benchmark (`dense_only`, `sparse_only`, `hybrid_rrf`, optional `hybrid_rrf_rerank`) and persist results. |
| `GET` | `/v1/experiments/{experiment_id}` | Bearer | Return full experiment arm comparison and per-query diagnostics. |
| `DELETE` | `/v1/experiments/{experiment_id}` | Bearer | Delete a saved experiment run. |
