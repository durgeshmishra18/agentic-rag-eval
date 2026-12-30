"""API schemas for document ingestion and management endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    title: str
    file_type: str
    chunk_count: int
    content_hash: str
    replaced_existing: bool
    latency_ms: float
    chunk_ids: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    doc_id: str
    source: str
    title: str
    file_type: str
    content_hash: str
    tags: list[str] = Field(default_factory=list)
    chunk_count: int


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: list[DocumentSummary]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted: bool
