"""Centralized Pydantic BaseSettings configuration for the Agentic RAG Service."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["gemini", "groq", "openai", "ollama"]
QdrantMode = Literal["http", "memory", "path"]
RerankerBackend = Literal["auto", "fastembed", "sentence_transformers"]


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Service ---
    app_name: str = "agentic-rag-eval"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # --- LLM Provider ---
    llm_provider: LLMProviderName = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=45.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_max_output_tokens: int = Field(default=2048, ge=64, le=16384)

    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    # --- Qdrant ---
    qdrant_mode: QdrantMode = "http"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_path: str = "./data/qdrant_local"
    qdrant_collection_name: str = "technical_docs"
    qdrant_timeout_seconds: int = Field(default=30, ge=1)

    # --- Embeddings ---
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    dense_vector_dim: int = 384
    sparse_embedding_model: str = "Qdrant/bm25"
    embedding_cache_dir: str | None = None
    embedding_batch_size: int = Field(default=32, ge=1)

    # --- Retrieval & Reranking ---
    prefetch_limit: int = Field(default=25, ge=1, le=200)
    rrf_top_k: int = Field(default=15, ge=1, le=100)
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_backend: RerankerBackend = "auto"
    reranker_device: Literal["cpu", "cuda", "mps"] = "cpu"
    reranker_top_k: int = Field(default=5, ge=1, le=50)
    reranker_min_score: float = 0.0

    # --- Ingestion ---
    chunk_size_tokens: int = Field(default=450, ge=50, le=2000)
    chunk_overlap_tokens: int = Field(default=80, ge=0, le=500)
    min_chunk_chars: int = Field(default=40, ge=1)
    supported_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".md", ".markdown", ".txt", ".docx"]
    )
    max_upload_mb: int = Field(default=25, ge=1, le=200)
    upload_storage_dir: str = "./data/uploads"

    # --- Database ---
    database_url: str = "sqlite:///./data/app.db"

    # --- Authentication & Security ---
    auth_required: bool = True
    jwt_secret_key: str = "dev-only-change-me-in-production-use-strong-32byte-secret"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=1440, ge=5, le=43200)
    rate_limit_enabled: bool = True
    rate_limit_query_per_minute: int = Field(default=30, ge=1, le=1000)
    rate_limit_auth_per_minute: int = Field(default=30, ge=1, le=1000)

    # --- Agentic RAG ---
    max_rewrite_retries: int = Field(default=2, ge=0, le=5)
    max_sub_queries: int = Field(default=3, ge=1, le=6)
    relevance_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    min_grounded_coverage: float = Field(default=0.6, ge=0.0, le=1.0)
    enable_multi_hop: bool = True
    enable_strict_citation_verification: bool = True
    citation_min_quote_similarity: float = Field(default=0.85, ge=0.5, le=1.0)

    # --- Observability ---
    otel_enabled: bool = True
    otel_service_name: str = "agentic-rag-eval"
    otel_exporter_otlp_endpoint: str | None = None
    otel_console_export: bool = False
    phoenix_enabled: bool = False
    phoenix_collector_endpoint: str = "http://localhost:6006/v1/traces"
    phoenix_project_name: str = "agentic-rag-eval"

    # --- Evaluation Budgets ---
    eval_max_avg_latency_ms: float = 8000.0
    eval_max_p95_latency_ms: float = 15000.0
    eval_max_tokens_per_query: int = 6000
    eval_min_citation_accuracy: float = 0.90
    eval_min_refusal_f1: float = 0.80

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size_tokens", 450)
        if v >= chunk_size:
            raise ValueError(
                f"chunk_overlap_tokens ({v}) must be < chunk_size_tokens ({chunk_size})"
            )
        return v

    @field_validator("supported_extensions")
    @classmethod
    def normalize_extensions(cls, v: list[str]) -> list[str]:
        return [ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in v]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
