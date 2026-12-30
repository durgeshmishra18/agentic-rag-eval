"""Document ingestion, listing, and deletion routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from src.api.dependencies import AppContainer, get_container
from src.api.schemas.documents import (
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentSummary,
    IngestResponse,
)

router = APIRouter(prefix="/v1/documents", tags=["documents"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: Annotated[UploadFile, File(...)],
    container: ContainerDep,
    tags: Annotated[
        str | None, Form(description="Comma-separated metadata tags")
    ] = None,
    replace_existing: Annotated[bool, Form()] = True,
) -> IngestResponse:
    """Upload and index a PDF or Markdown technical document into Qdrant."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
        )

    content = await file.read()
    parsed_tags = [t.strip() for t in tags.split(",") if t.strip()] if tags else None

    try:
        result = await container.get_ingestion_service().ingest_bytes(
            content,
            file.filename,
            tags=parsed_tags,
            replace_existing=replace_existing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return IngestResponse(
        doc_id=result.doc_id,
        source=result.source,
        title=result.title,
        file_type=result.file_type,
        chunk_count=result.chunk_count,
        content_hash=result.content_hash,
        replaced_existing=result.replaced_existing,
        latency_ms=result.latency_ms,
        chunk_ids=result.chunk_ids,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(container: ContainerDep) -> DocumentListResponse:
    """List all indexed documents and their chunk counts."""
    docs = [DocumentSummary(**d) for d in container.store.list_documents()]
    return DocumentListResponse(total_documents=len(docs), documents=docs)


@router.delete("/{doc_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    doc_id: str,
    container: ContainerDep,
) -> DeleteDocumentResponse:
    """Delete all indexed chunks belonging to `doc_id`."""
    existing = {d["doc_id"] for d in container.store.list_documents()}
    if doc_id not in existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id!r} not found.",
        )
    container.store.delete_document(doc_id)
    return DeleteDocumentResponse(doc_id=doc_id, deleted=True)
