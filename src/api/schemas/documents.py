"""API schemas for document ingestion, chunk inspection, and management endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    id: str | None = None
    doc_id: str
    source: str
    title: str
    file_type: str
    chunk_count: int
    content_hash: str
    replaced_existing: bool
    duplicate_content: bool = False
    status: str = "indexed"
    collection_id: str | None = None
    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 80
    latency_ms: float
    chunk_ids: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    id: str | None = None
    doc_id: str
    source: str
    filename: str | None = None
    title: str
    file_type: str
    file_size_bytes: int = 0
    content_hash: str
    tags: list[str] = Field(default_factory=list)
    collection_id: str | None = None
    collection_name: str | None = None
    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 80
    chunk_count: int
    status: str = "indexed"
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: list[DocumentSummary]


class DocumentChunkItem(BaseModel):
    chunk_id: str
    chunk_index: int
    section: str = ""
    page_number: int | None = None
    token_count: int = 0
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunksResponse(BaseModel):
    doc_id: str
    total_chunks: int
    chunks: list[DocumentChunkItem]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted: bool
