# System Diagrams (Mermaid)

All diagrams use standard Mermaid syntax and can be rendered directly on GitHub, VS Code, or Mermaid Live Editor.

## 1. High-Level System Architecture

```mermaid
flowchart TB
    User["User Browser"] --> FE["React + TypeScript + Vite SPA"]
    FE -->|"REST / JWT / SSE"| API["FastAPI Backend"]

    subgraph Security["Auth & Middleware"]
        API --> Auth["JWT + bcrypt Auth"]
        API --> RL["Sliding-Window Rate Limiter"]
        API --> OTel["OpenTelemetry + Structured Logs"]
    end

    API --> DB[("SQLAlchemy DB (SQLite / PostgreSQL)")]
    API --> Store["Disk Upload Storage (Reprocessing)"]
    API --> Ingest["Ingestion Pipeline (PDF/MD/TXT/DOCX)"]
    API --> Agent["LangGraph Agentic RAG Runner"]
    API --> Exp["Ablation Experimentation Runner"]

    Ingest --> Embed["FastEmbed (BGE-small + BM25 IDF)"]
    Embed --> Qdrant[("Qdrant Vector DB (Dense + Sparse + RRF)")]
    Agent --> Retriever["Hybrid Retriever + Optional Cross-Encoder"]
    Retriever --> Qdrant
    Agent --> LLM["Multi-Provider LLM (Gemini / Groq / OpenAI / Ollama)"]
    Agent --> Verifier["Deterministic 3-Tier Citation Verifier"]
    Exp --> Retriever
```

## 2. LangGraph Agentic RAG Workflow

```mermaid
stateDiagram-v2
    [*] --> route
    route --> retrieve: direct_rag or multi_hop
    route --> refuse: out_of_scope

    retrieve --> grade
    grade --> generate: is_relevant == true
    grade --> rewrite: is_relevant == false and rewrite_count < max_retries
    grade --> refuse: rewrite_count >= max_retries

    rewrite --> retrieve
    generate --> verify
    verify --> [*]: verified (strict threshold met)
    verify --> refuse: insufficient evidence or verification failed
    refuse --> [*]
```

## 3. Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    USERS ||--o{ COLLECTIONS : owns
    USERS ||--o{ DOCUMENTS : owns
    USERS ||--o{ CONVERSATIONS : owns
    USERS ||--o{ QUERY_RECORDS : executes
    USERS ||--o{ EVALUATION_EXPERIMENTS : runs
    COLLECTIONS ||--o{ DOCUMENTS : groups
    COLLECTIONS ||--o{ CONVERSATIONS : scopes
    CONVERSATIONS ||--o{ QUERY_RECORDS : contains
    EVALUATION_EXPERIMENTS ||--o{ EXPERIMENT_ARM_RESULTS : records

    USERS {
        string id PK
        string email UK
        string full_name
        string password_hash
        string role
        bool is_active
        datetime created_at
    }
    COLLECTIONS {
        string id PK
        string owner_id FK
        string name
        string description
        datetime created_at
    }
    DOCUMENTS {
        string id PK
        string doc_id
        string owner_id FK
        string collection_id FK
        string filename
        string file_type
        string content_hash
        int chunk_size_tokens
        int chunk_overlap_tokens
        int chunk_count
        string status
        string error_message
    }
    CONVERSATIONS {
        string id PK
        string owner_id FK
        string collection_id FK
        string title
        datetime updated_at
    }
    QUERY_RECORDS {
        string id PK
        string conversation_id FK
        string owner_id FK
        string query_text
        string answer_text
        bool refused
        string route
        int rewrite_count
        float citation_accuracy
        float total_latency_ms
        int total_tokens
        int human_rating
        float human_faithfulness
    }
    EVALUATION_EXPERIMENTS {
        string id PK
        string owner_id FK
        string name
        string dataset_name
        int top_k
        bool include_reranker
        int queries_evaluated
        string status
    }
    EXPERIMENT_ARM_RESULTS {
        string id PK
        string experiment_id FK
        string arm_name
        float hit_rate_at_k
        float recall_at_k
        float precision_at_k
        float mrr_at_k
        float ndcg_at_k
        float avg_latency_ms
        float p95_latency_ms
    }
```

## 4. Query Execution Sequence Diagram (SSE Streaming)

```mermaid
sequenceDiagram
    actor User
    participant UI as React ChatPage
    participant API as FastAPI /v1/query/stream
    participant LG as LangGraph StateGraph
    participant Q as Qdrant Vector DB
    participant LLM as Configured LLM
    participant V as Citation Verifier
    participant DB as SQLite/PostgreSQL

    User->>UI: Submit question
    UI->>API: POST /v1/query/stream (Bearer JWT)
    API->>DB: Resolve/create Conversation
    API-->>UI: SSE event: meta {conversation_id}
    API->>LG: run_stream(query, owner_id filter)
    LG->>LLM: Route query
    LG-->>UI: SSE event: node {route}
    LG->>Q: Hybrid Prefetch + RRF (scoped by owner_id)
    LG-->>UI: SSE event: node {retrieve}
    LG->>LLM: Grade relevance
    LG-->>UI: SSE event: node {grade}
    opt Relevance below threshold & retries left
        LG->>LLM: Rewrite query
        LG-->>UI: SSE event: node {rewrite}
        LG->>Q: Re-retrieve chunks
        LG-->>UI: SSE event: node {retrieve}
    end
    LG->>LLM: Generate DraftAnswer + claims/quotes
    LG-->>UI: SSE event: node {generate}
    LG->>V: Verify every claim deterministically
    LG-->>UI: SSE event: node {verify}
    API->>DB: Persist QueryRecord (answer, citations, trace, cost)
    API-->>UI: SSE event: final {QueryResponse}
    UI-->>User: Render answer, verified/rejected citations, trace
```

## 5. Data Flow Diagram (DFD — Level 1)

```mermaid
flowchart LR
    ExtUser(["End User"]) --> P1["1.0 Authenticate & Manage Collections"]
    P1 --> DS1[("SQLite/PG Users & Collections")]
    ExtUser --> P2["2.0 Ingest & Chunk Documents"]
    P2 --> DS2[("Disk Upload Store")]
    P2 --> DS3[("Qdrant Dense+BM25 Vectors")]
    P2 --> DS1
    ExtUser --> P3["3.0 Agentic QA & Verification"]
    P3 --> DS3
    P3 --> ExtLLM(["Cloud/Local LLM Provider"])
    P3 --> DS4[("Query & Trace History DB")]
    ExtUser --> P4["4.0 Ablation Experimentation"]
    DS5[("Eval JSONL Datasets")] --> P4
    P4 --> DS4
```

## 6. Deployment Diagram (Docker Compose)

```mermaid
flowchart LR
    Client["Browser (localhost:5173)"] --> Nginx["Container: frontend (Nginx :80)"]
    Nginx -->|"Proxy /v1, /health, /metrics"| Backend["Container: api (FastAPI/Uvicorn :8000)"]
    Backend --> Qdrant["Container: qdrant (v1.13.4 :6333)"]
    Backend -.->|"Optional profile: observability"| Phoenix["Container: phoenix (:6006)"]
    Backend --- VolDB[("Volume: app_db_data")]
    Backend --- VolUp[("Volume: app_uploads")]
    Backend --- VolCache[("Volume: fastembed_cache")]
    Qdrant --- VolQ[("Volume: qdrant_storage")]
```
