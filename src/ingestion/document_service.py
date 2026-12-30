"""High-level document ingestion service orchestrating parsing, chunking, embedding, and storage."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.chunker import DocumentChunk, chunk_document
from src.ingestion.embeddings import EmbeddingProvider, get_embedding_provider
from src.ingestion.parser import ParsedDocument, parse_document_bytes, parse_document_file
from src.ingestion.qdrant_store import QdrantHybridStore
from src.observability.logging import get_logger
from src.observability.metrics import get_service_metrics
from src.observability.tracing import traced_span

logger = get_logger(__name__)


@dataclass(slots=True)
class IngestionResult:
    """Summary of a single document ingestion operation."""

    doc_id: str
    source: str
    title: str
    file_type: str
    chunk_count: int
    content_hash: str
    latency_ms: float
    replaced_existing: bool = False
    chunk_ids: list[str] = field(default_factory=list)


class DocumentIngestionService:
    """Coordinates end-to-end document parsing, chunking, embedding, and Qdrant indexing."""

    def __init__(
        self,
        store: QdrantHybridStore,
        embedder: EmbeddingProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_provider(self.settings)

    def _index_parsed_document(
        self,
        doc: ParsedDocument,
        *,
        replace_existing: bool = True,
    ) -> IngestionResult:
        start = time.perf_counter()
        with traced_span(
            "ingestion.index_document",
            attributes={"doc.id": doc.doc_id, "doc.source": doc.source, "doc.type": doc.file_type},
        ) as span:
            chunks: list[DocumentChunk] = chunk_document(
                doc,
                chunk_size_tokens=self.settings.chunk_size_tokens,
                chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
                min_chunk_chars=self.settings.min_chunk_chars,
            )
            if not chunks:
                raise ValueError(f"Document {doc.source!r} produced zero indexable chunks.")

            texts = [c.text for c in chunks]
            embeddings = self.embedder.embed_documents(texts)

            replaced = False
            if replace_existing:
                existing_docs = {d["doc_id"] for d in self.store.list_documents()}
                if doc.doc_id in existing_docs:
                    self.store.delete_document(doc.doc_id)
                    replaced = True

            indexed = self.store.upsert_chunks(chunks, embeddings.dense, embeddings.sparse)
            latency_ms = (time.perf_counter() - start) * 1000.0
            span.set_attribute("ingestion.chunk_count", indexed)
            span.set_attribute("ingestion.latency_ms", round(latency_ms, 2))

            get_service_metrics().record_ingestion(documents=1, chunks=indexed)
            logger.info(
                "document_ingested",
                extra={
                    "doc_id": doc.doc_id,
                    "source": doc.source,
                    "chunks": indexed,
                    "replaced": replaced,
                    "latency_ms": round(latency_ms, 2),
                },
            )
            return IngestionResult(
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                file_type=doc.file_type,
                chunk_count=indexed,
                content_hash=doc.content_hash,
                latency_ms=round(latency_ms, 2),
                replaced_existing=replaced,
                chunk_ids=[c.chunk_id for c in chunks],
            )

    def ingest_bytes_sync(
        self,
        content_bytes: bytes,
        filename: str,
        *,
        tags: list[str] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        replace_existing: bool = True,
    ) -> IngestionResult:
        """Synchronously parse, chunk, embed, and index raw uploaded file bytes."""
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content_bytes) > max_bytes:
            raise ValueError(
                f"File {filename!r} exceeds maximum allowed size of {self.settings.max_upload_mb} MB."
            )
        ext = Path(filename).suffix.lower()
        if ext not in self.settings.supported_extensions:
            raise ValueError(
                f"Unsupported extension {ext!r}. Allowed: {self.settings.supported_extensions}"
            )
        meta = dict(extra_metadata or {})
        if tags:
            meta["tags"] = tags
        parsed = parse_document_bytes(content_bytes, filename, extra_metadata=meta)
        return self._index_parsed_document(parsed, replace_existing=replace_existing)

    async def ingest_bytes(
        self,
        content_bytes: bytes,
        filename: str,
        *,
        tags: list[str] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        replace_existing: bool = True,
    ) -> IngestionResult:
        """Async wrapper executing CPU-bound parsing/embedding off the event loop."""
        return await asyncio.to_thread(
            self.ingest_bytes_sync,
            content_bytes,
            filename,
            tags=tags,
            extra_metadata=extra_metadata,
            replace_existing=replace_existing,
        )

    def ingest_file(
        self,
        path: Path,
        *,
        base_dir: Path | None = None,
        tags: list[str] | None = None,
        replace_existing: bool = True,
    ) -> IngestionResult:
        """Ingest a single PDF or Markdown file from disk."""
        meta = {"tags": tags} if tags else {}
        parsed = parse_document_file(path, base_dir=base_dir, extra_metadata=meta)
        return self._index_parsed_document(parsed, replace_existing=replace_existing)

    def ingest_directory(
        self,
        directory: Path,
        *,
        recursive: bool = True,
        tags: list[str] | None = None,
        replace_existing: bool = True,
    ) -> list[IngestionResult]:
        """Discover and ingest all supported documents in a directory."""
        if not directory.exists():
            raise FileNotFoundError(f"Documents directory not found: {directory}")

        pattern = "**/*" if recursive else "*"
        files = sorted(
            p
            for p in directory.glob(pattern)
            if p.is_file() and p.suffix.lower() in self.settings.supported_extensions
        )
        results: list[IngestionResult] = []
        for path in files:
            results.append(
                self.ingest_file(
                    path,
                    base_dir=directory,
                    tags=tags,
                    replace_existing=replace_existing,
                )
            )
        return results
