"""Unit tests for Qdrant hybrid store schema, RRF fusion, filtering, and reranking."""

from __future__ import annotations

from pathlib import Path

from qdrant_client import models

from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.qdrant_store import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, QdrantHybridStore
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievalFilter
from src.retrieval.reranker import _sigmoid


def test_qdrant_collection_schema_named_dense_and_sparse_idf(
    memory_store: QdrantHybridStore,
) -> None:
    info = memory_store.client.get_collection(memory_store.collection_name)
    vectors = info.config.params.vectors
    sparse = info.config.params.sparse_vectors

    assert isinstance(vectors, dict)
    assert DENSE_VECTOR_NAME in vectors
    assert vectors[DENSE_VECTOR_NAME].size == 384
    assert vectors[DENSE_VECTOR_NAME].distance == models.Distance.COSINE

    assert isinstance(sparse, dict)
    assert SPARSE_VECTOR_NAME in sparse
    assert sparse[SPARSE_VECTOR_NAME].modifier == models.Modifier.IDF


def test_ingest_replace_list_delete_idempotency(
    memory_store: QdrantHybridStore,
    fake_embedder,
    test_settings,
) -> None:
    service = DocumentIngestionService(
        store=memory_store,
        embedder=fake_embedder,
        settings=test_settings,
    )
    content = b"# Alpha\n\nAlpha describes Qdrant hybrid vector fusion using RRF and BM25.\n"
    res1 = service.ingest_bytes_sync(content, "alpha.md", tags=["retrieval"])
    assert res1.replaced_existing is False
    assert res1.chunk_count >= 1

    # Re-ingest same filename should replace existing chunks without duplicating
    res2 = service.ingest_bytes_sync(content, "alpha.md", tags=["retrieval", "v2"])
    assert res2.doc_id == res1.doc_id
    assert res2.replaced_existing is True

    docs = memory_store.list_documents()
    assert len(docs) == 1
    assert docs[0]["doc_id"] == res1.doc_id
    assert docs[0]["chunk_count"] == res2.chunk_count

    memory_store.delete_document(res1.doc_id)
    assert memory_store.list_documents() == []


def test_hybrid_dense_sparse_retrieval_and_filters(
    memory_store: QdrantHybridStore,
    fake_embedder,
    fake_reranker,
    test_settings,
) -> None:
    service = DocumentIngestionService(
        store=memory_store,
        embedder=fake_embedder,
        settings=test_settings,
    )
    service.ingest_directory(Path("data/documents"))
    retriever = HybridRetriever(
        store=memory_store,
        embedder=fake_embedder,
        reranker=fake_reranker,
        settings=test_settings,
    )

    # All 3 retrieval modes return chunks
    for mode in ("hybrid", "dense", "sparse"):
        res = retriever.retrieve_sync(
            "BAAI/bge-small-en-v1.5 Qdrant bm25 Prefetch RRF",
            mode=mode,
            top_k=3,
            use_reranker=False,
        )
        assert res.mode == mode
        assert len(res.chunks) == 3
        assert res.reranked is False

    # Reranking updates rerank_score and ranks cleanly
    reranked = retriever.retrieve_sync(
        "BAAI/bge-small-en-v1.5 384-dimensional Cosine",
        mode="hybrid",
        top_k=3,
        use_reranker=True,
    )
    assert reranked.reranked is True
    assert reranked.chunks[0].rerank_score is not None
    assert reranked.chunks[0].rank == 1

    # Metadata filtering restricts strictly to PDF chunks
    filtered = retriever.retrieve_sync(
        "Docker Compose qdrant_storage",
        mode="hybrid",
        top_k=5,
        use_reranker=False,
        retrieval_filter=RetrievalFilter(file_types=["pdf"]),
    )
    assert len(filtered.chunks) > 0
    assert all(c.file_type == "pdf" for c in filtered.chunks)


def test_sigmoid_normalization_bounds() -> None:
    assert 0.0 < _sigmoid(-100.0) < 0.01
    assert abs(_sigmoid(0.0) - 0.5) < 1e-6
    assert 0.99 < _sigmoid(100.0) <= 1.0
