"""Document ingestion, listing, reprocessing, chunk inspection, and deletion routes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select

from src.api.auth import CurrentUserDep, DbDep
from src.api.dependencies import AppContainer, get_container
from src.api.schemas.documents import (
    DeleteDocumentResponse,
    DocumentChunkItem,
    DocumentChunksResponse,
    DocumentListResponse,
    DocumentSummary,
    IngestResponse,
)
from src.db.models import Collection, DocumentRecord
from src.ingestion.parser import compute_content_hash, sanitize_filename
from src.observability.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/documents", tags=["documents"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


def _safe_upload_path(base_dir: str, owner_id: str, doc_id: str, safe_name: str) -> Path:
    root = Path(base_dir).resolve()
    target_dir = (root / owner_id).resolve()
    if root not in target_dir.parents and target_dir != root:
        raise ValueError("Invalid upload storage path.")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = (target_dir / f"{doc_id}_{safe_name}").resolve()
    if target_dir not in target.parents:
        raise ValueError("Path traversal detected.")
    return target


def _doc_to_summary(doc: DocumentRecord, col_names: dict[str, str]) -> DocumentSummary:
    return DocumentSummary(
        id=doc.id,
        doc_id=doc.doc_id,
        source=doc.source,
        filename=doc.filename,
        title=doc.title or doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        content_hash=doc.content_hash,
        tags=doc.tags or [],
        collection_id=doc.collection_id,
        collection_name=col_names.get(doc.collection_id) if doc.collection_id else None,
        chunk_size_tokens=doc.chunk_size_tokens,
        chunk_overlap_tokens=doc.chunk_overlap_tokens,
        chunk_count=doc.chunk_count,
        status=doc.status,
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: Annotated[UploadFile, File(...)],
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
    tags: Annotated[
        str | None, Form(description="Comma-separated metadata tags")
    ] = None,
    collection_id: Annotated[str | None, Form()] = None,
    chunk_size_tokens: Annotated[int | None, Form(ge=50, le=2000)] = None,
    chunk_overlap_tokens: Annotated[int | None, Form(ge=0, le=500)] = None,
    replace_existing: Annotated[bool, Form()] = True,
) -> IngestResponse:
    """Upload, persist, and index a PDF, Markdown, TXT, or DOCX document into Qdrant."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
        )

    try:
        safe_name = sanitize_filename(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    ext = Path(safe_name).suffix.lower()
    if ext not in container.settings.supported_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported extension {ext!r}. Allowed: {container.settings.supported_extensions}"
            ),
        )

    eff_chunk_size = chunk_size_tokens or container.settings.chunk_size_tokens
    eff_overlap = (
        container.settings.chunk_overlap_tokens
        if chunk_overlap_tokens is None
        else chunk_overlap_tokens
    )
    if eff_overlap >= eff_chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"chunk_overlap_tokens ({eff_overlap}) must be less than "
                f"chunk_size_tokens ({eff_chunk_size})."
            ),
        )

    # Verify collection ownership if specified
    resolved_collection_id = collection_id or None
    if resolved_collection_id:
        col = db.scalar(
            select(Collection).where(
                Collection.id == resolved_collection_id,
                Collection.owner_id == current_user.id,
            )
        )
        if col is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Specified collection was not found.",
            )

    content = await file.read()
    max_bytes = container.settings.max_upload_mb * 1024 * 1024
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {container.settings.max_upload_mb} MB.",
        )

    parsed_tags = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    content_hash = compute_content_hash(content)

    scoped_digest = hashlib.sha256(
        f"{current_user.id}:{safe_name.strip().lower()}".encode()
    ).hexdigest()[:16]
    scoped_doc_id = f"doc_{scoped_digest}"

    duplicate_content = (
        db.scalar(
            select(DocumentRecord).where(
                DocumentRecord.owner_id == current_user.id,
                DocumentRecord.content_hash == content_hash,
                DocumentRecord.doc_id != scoped_doc_id,
            )
        )
        is not None
    )

    storage_path_str: str | None = None
    try:
        storage_path = _safe_upload_path(
            container.settings.upload_storage_dir,
            current_user.id,
            scoped_doc_id,
            safe_name,
        )
        storage_path.write_bytes(content)
        storage_path_str = str(storage_path)
    except Exception as exc:
        logger.warning("upload_disk_persist_failed", extra={"error": str(exc)})

    existing_rec = db.scalar(
        select(DocumentRecord).where(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.doc_id == scoped_doc_id,
        )
    )
    if existing_rec is None:
        doc_rec = DocumentRecord(
            doc_id=scoped_doc_id,
            owner_id=current_user.id,
            collection_id=resolved_collection_id,
            filename=safe_name,
            source=safe_name,
            title=Path(safe_name).stem.replace("_", " ").replace("-", " "),
            file_type=ext.lstrip("."),
            file_size_bytes=len(content),
            content_hash=content_hash,
            tags=parsed_tags,
            chunk_size_tokens=eff_chunk_size,
            chunk_overlap_tokens=eff_overlap,
            chunk_count=0,
            status="processing",
            error_message=None,
            storage_path=storage_path_str,
        )
        db.add(doc_rec)
    else:
        doc_rec = existing_rec
        doc_rec.collection_id = resolved_collection_id
        doc_rec.filename = safe_name
        doc_rec.source = safe_name
        doc_rec.file_size_bytes = len(content)
        doc_rec.content_hash = content_hash
        doc_rec.tags = parsed_tags
        doc_rec.chunk_size_tokens = eff_chunk_size
        doc_rec.chunk_overlap_tokens = eff_overlap
        doc_rec.status = "processing"
        doc_rec.error_message = None
        if storage_path_str:
            doc_rec.storage_path = storage_path_str

    db.commit()
    db.refresh(doc_rec)

    try:
        result = await container.get_ingestion_service().ingest_bytes(
            content,
            safe_name,
            tags=parsed_tags or None,
            replace_existing=replace_existing,
            owner_id=current_user.id,
            collection_id=resolved_collection_id,
            chunk_size_tokens=eff_chunk_size,
            chunk_overlap_tokens=eff_overlap,
        )
    except ValueError as exc:
        doc_rec.status = "failed"
        doc_rec.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        doc_rec.status = "failed"
        doc_rec.error_message = str(exc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document: {exc}",
        ) from exc

    doc_rec.title = result.title
    doc_rec.file_type = result.file_type
    doc_rec.chunk_count = result.chunk_count
    doc_rec.status = "indexed"
    doc_rec.error_message = None
    db.commit()
    db.refresh(doc_rec)

    return IngestResponse(
        id=doc_rec.id,
        doc_id=result.doc_id,
        source=result.source,
        title=result.title,
        file_type=result.file_type,
        chunk_count=result.chunk_count,
        content_hash=result.content_hash,
        replaced_existing=result.replaced_existing,
        duplicate_content=duplicate_content,
        status=doc_rec.status,
        collection_id=doc_rec.collection_id,
        chunk_size_tokens=eff_chunk_size,
        chunk_overlap_tokens=eff_overlap,
        latency_ms=result.latency_ms,
        chunk_ids=result.chunk_ids,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: CurrentUserDep,
    db: DbDep,
    collection_id: Annotated[str | None, Query()] = None,
) -> DocumentListResponse:
    """List documents owned by the authenticated user (optionally filtered by collection)."""
    stmt = (
        select(DocumentRecord)
        .where(DocumentRecord.owner_id == current_user.id)
        .order_by(DocumentRecord.created_at.desc())
    )
    if collection_id:
        stmt = stmt.where(DocumentRecord.collection_id == collection_id)
    records = db.scalars(stmt).all()
    col_names = {
        c.id: c.name
        for c in db.scalars(select(Collection).where(Collection.owner_id == current_user.id)).all()
    }
    docs = [_doc_to_summary(d, col_names) for d in records]
    return DocumentListResponse(total_documents=len(docs), documents=docs)


@router.get("/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def list_document_chunks(
    doc_id: str,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
) -> DocumentChunksResponse:
    """Inspect indexed Qdrant chunks for a user-owned document."""
    doc_rec = db.scalar(
        select(DocumentRecord).where(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.doc_id == doc_id,
        )
    )
    if doc_rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id!r} not found.",
        )
    raw_chunks = container.store.get_document_chunks(doc_id, owner_id=current_user.id)
    items = [
        DocumentChunkItem(
            chunk_id=str(c.get("chunk_id", "")),
            chunk_index=int(c.get("chunk_index", 0)),
            section=str(c.get("section", "")),
            page_number=c.get("page_number"),
            token_count=int(c.get("token_count", 0)),
            text=str(c.get("text", "")),
            metadata=c.get("metadata") or {},
        )
        for c in raw_chunks
    ]
    return DocumentChunksResponse(doc_id=doc_id, total_chunks=len(items), chunks=items)


@router.post("/{doc_id}/reprocess", response_model=IngestResponse)
async def reprocess_document(
    doc_id: str,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
    chunk_size_tokens: Annotated[int | None, Form(ge=50, le=2000)] = None,
    chunk_overlap_tokens: Annotated[int | None, Form(ge=0, le=500)] = None,
) -> IngestResponse:
    """Re-parse and re-index a previously uploaded document using its saved original bytes."""
    doc_rec = db.scalar(
        select(DocumentRecord).where(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.doc_id == doc_id,
        )
    )
    if doc_rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id!r} not found.",
        )
    if not doc_rec.storage_path or not Path(doc_rec.storage_path).exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Original file bytes are not stored on disk; please re-upload the document.",
        )

    eff_chunk_size = chunk_size_tokens or doc_rec.chunk_size_tokens
    eff_overlap = (
        doc_rec.chunk_overlap_tokens if chunk_overlap_tokens is None else chunk_overlap_tokens
    )
    if eff_overlap >= eff_chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_overlap_tokens must be less than chunk_size_tokens.",
        )

    content = Path(doc_rec.storage_path).read_bytes()
    doc_rec.status = "processing"
    doc_rec.error_message = None
    db.commit()

    try:
        result = await container.get_ingestion_service().ingest_bytes(
            content,
            doc_rec.filename,
            tags=doc_rec.tags or None,
            replace_existing=True,
            owner_id=current_user.id,
            collection_id=doc_rec.collection_id,
            chunk_size_tokens=eff_chunk_size,
            chunk_overlap_tokens=eff_overlap,
        )
    except Exception as exc:
        doc_rec.status = "failed"
        doc_rec.error_message = str(exc)
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    doc_rec.chunk_size_tokens = eff_chunk_size
    doc_rec.chunk_overlap_tokens = eff_overlap
    doc_rec.chunk_count = result.chunk_count
    doc_rec.status = "indexed"
    doc_rec.error_message = None
    db.commit()

    return IngestResponse(
        id=doc_rec.id,
        doc_id=result.doc_id,
        source=result.source,
        title=result.title,
        file_type=result.file_type,
        chunk_count=result.chunk_count,
        content_hash=result.content_hash,
        replaced_existing=True,
        status=doc_rec.status,
        collection_id=doc_rec.collection_id,
        chunk_size_tokens=eff_chunk_size,
        chunk_overlap_tokens=eff_overlap,
        latency_ms=result.latency_ms,
        chunk_ids=result.chunk_ids,
    )


@router.delete("/{doc_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    doc_id: str,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
) -> DeleteDocumentResponse:
    """Delete a user-owned document record, its saved file, and all Qdrant chunks."""
    doc_rec = db.scalar(
        select(DocumentRecord).where(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.doc_id == doc_id,
        )
    )
    if doc_rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id!r} not found.",
        )

    container.store.delete_document(doc_id, owner_id=current_user.id)

    if doc_rec.storage_path:
        try:
            p = Path(doc_rec.storage_path)
            if p.exists():
                p.unlink()
        except Exception as exc:
            logger.warning("upload_file_cleanup_failed", extra={"error": str(exc)})

    db.delete(doc_rec)
    db.commit()
    return DeleteDocumentResponse(doc_id=doc_id, deleted=True)
