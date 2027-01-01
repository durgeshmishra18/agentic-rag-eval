"""API schemas for retrieval, agentic RAG query, and manual feedback endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.agent.state import CitationClaim, RouteType, TraceStep, VerificationReport
from src.retrieval.models import RetrievalFilter, RetrievalMode, RetrievedChunk


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=25)
    prefetch_limit: int | None = Field(default=None, ge=1, le=100)
    use_reranker: bool | None = None
    collection_id: str | None = None
    filters: RetrievalFilter | None = None


class RetrieveResponse(BaseModel):
    query: str
    mode: RetrievalMode
    reranked: bool
    candidates_considered: int
    chunks: list[RetrievedChunk]
    embed_latency_ms: float
    search_latency_ms: float
    rerank_latency_ms: float
    total_latency_ms: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    conversation_id: str | None = None
    collection_id: str | None = None
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool | None = None
    max_retries: int | None = Field(default=None, ge=0, le=5)
    filters: RetrievalFilter | None = None
    include_chunks: bool = True
    include_trace: bool = True


class UsageSummary(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_calls: int = 0
    breakdown: list[dict[str, Any]] = Field(default_factory=list)


class QueryResponse(BaseModel):
    id: str | None = None
    conversation_id: str | None = None
    query: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    route: RouteType
    is_multi_hop: bool = False
    sub_queries: list[str] = Field(default_factory=list)
    rewrite_count: int = 0
    rewritten_queries: list[str] = Field(default_factory=list)
    relevance_score: float = 0.0
    confidence: float = 0.0
    citations: list[CitationClaim] = Field(default_factory=list)
    verification: VerificationReport
    usage: UsageSummary
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    trace_id: str | None = None
    trace: list[TraceStep] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] | None = None


class QueryFeedbackRequest(BaseModel):
    human_rating: int | None = Field(default=None, ge=-1, le=1)
    human_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    human_answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    human_notes: str | None = Field(default=None, max_length=1000)
