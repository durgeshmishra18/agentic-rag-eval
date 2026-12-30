"""Integration test verifying real FastEmbed (BGE-small + BM25) with Qdrant RRF fusion."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.embeddings import EmbeddingProvider
from src.ingestion.qdrant_store import QdrantHybridStore
from src.retrieval.hybrid_retriever import HybridRetriever


@pytest.mark.integration
def test_real_fastembed_hybrid_rrf_retrieval() -> None:
    """End-to-end retrieval using real FastEmbed BAAI/bge-small-en-v1.5 and Qdrant/bm25."""
    settings = Settings(
        app_env="test",
        qdrant_mode="memory",
        qdrant_collection_name="integration_docs",
        reranker_enabled=False,
        otel_enabled=False,
    )
    store = QdrantHybridStore(mode="memory", collection_name=settings.qdrant_collection_name)
    embedder = EmbeddingProvider(
        dense_model_name="BAAI/bge-small-en-v1.5",
        sparse_model_name="Qdrant/bm25",
    )
    service = DocumentIngestionService(store=store, embedder=embedder, settings=settings)
    results = service.ingest_directory(Path("data/documents"))
    assert len(results) == 5

    retriever = HybridRetriever(store=store, embedder=embedder, settings=settings)
    res = retriever.retrieve_sync(
        "What is the exact dense embedding model dimension and sparse modifier in Qdrant?",
        mode="hybrid",
        top_k=3,
        use_reranker=False,
    )
    assert len(res.chunks) == 3
    assert res.chunks[0].source == "qdrant_hybrid_search.md"
