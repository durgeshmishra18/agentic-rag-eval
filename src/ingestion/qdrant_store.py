"""Qdrant hybrid vector store with named dense (Cosine 384d) and BM25 sparse (IDF) vectors."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import Settings, get_settings
from src.ingestion.chunker import DocumentChunk
from src.observability.logging import get_logger

logger = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Deterministically convert a string chunk_id to a valid UUID5 for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantHybridStore:
    """Manages Qdrant collection schema, indexing, deletion, and native RRF hybrid search."""

    def __init__(
        self,
        *,
        client: QdrantClient | None = None,
        collection_name: str = "technical_docs",
        dense_dim: int = 384,
        mode: str = "http",
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        path: str = "./data/qdrant_local",
        timeout: int = 30,
    ) -> None:
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.mode = mode

        if client is not None:
            self.client = client
        elif mode == "memory":
            self.client = QdrantClient(":memory:")
        elif mode == "path":
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(url=url, api_key=api_key or None, timeout=timeout)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> QdrantHybridStore:
        cfg = settings or get_settings()
        return cls(
            collection_name=cfg.qdrant_collection_name,
            dense_dim=cfg.dense_vector_dim,
            mode=cfg.qdrant_mode,
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key,
            path=cfg.qdrant_path,
            timeout=cfg.qdrant_timeout_seconds,
        )

    def ensure_collection(self) -> None:
        """Create the Qdrant collection with named dense (Cosine 384) and sparse (IDF) vectors."""
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        # Payload indexes accelerate filtered retrieval on server deployments
        if self.mode == "http":
            for field_name in (
                "doc_id",
                "source",
                "file_type",
                "section",
                "tags",
                "owner_id",
                "collection_id",
            ):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:
                    logger.debug(
                        "payload_index_skipped",
                        extra={"field": field_name, "error": str(exc)},
                    )

        logger.info(
            "qdrant_collection_created",
            extra={
                "collection": self.collection_name,
                "dense_dim": self.dense_dim,
                "mode": self.mode,
            },
        )

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        dense_vectors: Sequence[list[float]],
        sparse_vectors: Sequence[models.SparseVector],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert paired dense + sparse vector points for chunks into Qdrant."""
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError(
                f"Length mismatch: chunks={len(chunks)}, dense={len(dense_vectors)}, "
                f"sparse={len(sparse_vectors)}"
            )
        if not chunks:
            return 0

        self.ensure_collection()
        points: list[models.PointStruct] = [
            models.PointStruct(
                id=chunk_id_to_point_id(chunk.chunk_id),
                vector={
                    DENSE_VECTOR_NAME: dense_vec,
                    SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload=chunk.to_payload(),
            )
            for chunk, dense_vec, sparse_vec in zip(
                chunks, dense_vectors, sparse_vectors, strict=True
            )
        ]

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

        return len(points)

    def delete_document(self, doc_id: str, *, owner_id: str | None = None) -> None:
        """Delete all points associated with a given doc_id (optionally scoped to owner_id)."""
        if not self.client.collection_exists(self.collection_name):
            return
        must: list[models.Condition] = [
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            )
        ]
        if owner_id is not None:
            must.append(
                models.FieldCondition(
                    key="owner_id",
                    match=models.MatchValue(value=owner_id),
                )
            )
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=models.Filter(must=must)),
            wait=True,
        )

    def list_documents(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        """Aggregate indexed document metadata by scrolling collection payloads."""
        if not self.client.collection_exists(self.collection_name):
            return []

        scroll_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="owner_id",
                        match=models.MatchValue(value=owner_id),
                    )
                ]
            )
            if owner_id is not None
            else None
        )

        docs: dict[str, dict[str, Any]] = {}
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                doc_id = str(payload.get("doc_id", ""))
                if not doc_id:
                    continue
                if doc_id not in docs:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "source": payload.get("source", ""),
                        "title": payload.get("title", ""),
                        "file_type": payload.get("file_type", ""),
                        "content_hash": payload.get("content_hash", ""),
                        "tags": payload.get("tags", []),
                        "owner_id": payload.get("owner_id"),
                        "collection_id": payload.get("collection_id"),
                        "chunk_count": 0,
                    }
                docs[doc_id]["chunk_count"] += 1

            if offset is None:
                break

        return sorted(docs.values(), key=lambda d: d["source"])

    def get_document_chunks(
        self,
        doc_id: str,
        *,
        owner_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return ordered chunk payloads for a single document."""
        if not self.client.collection_exists(self.collection_name):
            return []
        must: list[models.Condition] = [
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        ]
        if owner_id is not None:
            must.append(
                models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))
            )
        chunks: list[dict[str, Any]] = []
        offset = None
        while len(chunks) < limit:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(must=must),
                limit=min(100, limit - len(chunks)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                if rec.payload:
                    chunks.append(dict(rec.payload))
            if offset is None:
                break
        chunks.sort(key=lambda c: int(c.get("chunk_index", 0)))
        return chunks

    def get_chunk_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        """Retrieve a single chunk payload by its deterministic chunk_id."""
        if not self.client.collection_exists(self.collection_name):
            return None
        points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[chunk_id_to_point_id(chunk_id)],
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None
        return points[0].payload

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: models.SparseVector,
        *,
        prefetch_limit: int = 25,
        top_k: int = 15,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Run native Qdrant Prefetch (dense + BM25 sparse) fused via Reciprocal Rank Fusion."""
        if not self.client.collection_exists(self.collection_name):
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return list(response.points)

    def dense_search(
        self,
        dense_vector: list[float],
        *,
        top_k: int = 15,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Run dense-only Cosine similarity search (for ablations and fallback)."""
        if not self.client.collection_exists(self.collection_name):
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return list(response.points)

    def sparse_search(
        self,
        sparse_vector: models.SparseVector,
        *,
        top_k: int = 15,
        query_filter: models.Filter | None = None,
    ) -> list[models.ScoredPoint]:
        """Run BM25 sparse-only search (for ablations)."""
        if not self.client.collection_exists(self.collection_name):
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_vector,
            using=SPARSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        return list(response.points)

    def collection_stats(self) -> dict[str, Any]:
        """Return lightweight collection statistics."""
        if not self.client.collection_exists(self.collection_name):
            return {"exists": False, "collection": self.collection_name, "points_count": 0}
        info = self.client.get_collection(self.collection_name)
        return {
            "exists": True,
            "collection": self.collection_name,
            "points_count": info.points_count or 0,
            "status": str(info.status),
        }

    def health_check(self) -> bool:
        """Verify Qdrant connectivity."""
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.error("qdrant_health_check_failed", extra={"error": str(exc)})
            return False
