"""Pydantic data models for retrieval requests, filters, and scored chunks."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["hybrid", "dense", "sparse"]


class RetrievalFilter(BaseModel):
    """Structured metadata filters translated into Qdrant Filter conditions."""

    doc_ids: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    file_types: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    owner_id: str | None = None
    collection_id: str | None = None

    def is_empty(self) -> bool:
        return not (
            self.doc_ids
            or self.sources
            or self.file_types
            or self.sections
            or self.tags
            or self.owner_id
            or self.collection_id
        )


class RetrievedChunk(BaseModel):
    """Single retrieved document chunk with provenance and scoring details."""

    chunk_id: str
    doc_id: str
    source: str
    title: str = ""
    file_type: str = ""
    section: str = ""
    page_number: int | None = None
    chunk_index: int = 0
    text: str
    retrieval_score: float = 0.0
    rerank_score: float | None = None
    rank: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def effective_score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.retrieval_score


class RetrievalResult(BaseModel):
    """Result envelope returned by HybridRetriever."""

    query: str
    mode: RetrievalMode
    reranked: bool
    candidates_considered: int
    chunks: list[RetrievedChunk]
    embed_latency_ms: float = 0.0
    search_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
