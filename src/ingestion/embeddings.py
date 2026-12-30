"""Lazy-loaded FastEmbed dense (BGE-small 384d) and sparse (Qdrant/bm25) embedding service."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import models

from src.config import Settings, get_settings
from src.observability.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class HybridEmbeddings:
    """Paired dense and sparse vectors for documents or queries."""

    dense: list[list[float]]
    sparse: list[models.SparseVector]


class EmbeddingProvider:
    """Thread-safe singleton wrapper around FastEmbed dense and BM25 sparse models."""

    def __init__(
        self,
        *,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
        cache_dir: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.dense_model_name = dense_model_name
        self.sparse_model_name = sparse_model_name
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._dense_model = None
        self._sparse_model = None
        self._lock = threading.Lock()

    def _get_dense_model(self):
        if self._dense_model is None:
            with self._lock:
                if self._dense_model is None:
                    from fastembed import TextEmbedding

                    logger.info(
                        "loading_dense_embedding_model",
                        extra={"model": self.dense_model_name},
                    )
                    kwargs = {"model_name": self.dense_model_name}
                    if self.cache_dir:
                        kwargs["cache_dir"] = self.cache_dir
                    self._dense_model = TextEmbedding(**kwargs)
        return self._dense_model

    def _get_sparse_model(self):
        if self._sparse_model is None:
            with self._lock:
                if self._sparse_model is None:
                    from fastembed import SparseTextEmbedding

                    logger.info(
                        "loading_sparse_embedding_model",
                        extra={"model": self.sparse_model_name},
                    )
                    kwargs = {"model_name": self.sparse_model_name}
                    if self.cache_dir:
                        kwargs["cache_dir"] = self.cache_dir
                    self._sparse_model = SparseTextEmbedding(**kwargs)
        return self._sparse_model

    def embed_dense(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Generate dense 384-dim embeddings using BAAI/bge-small-en-v1.5."""
        if not texts:
            return []
        model = self._get_dense_model()
        fn = model.query_embed if is_query else model.embed
        vectors = list(fn(list(texts), batch_size=self.batch_size))
        return [v.tolist() for v in vectors]

    def embed_sparse(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
    ) -> list[models.SparseVector]:
        """Generate BM25 sparse vectors using Qdrant/bm25."""
        if not texts:
            return []
        model = self._get_sparse_model()
        fn = model.query_embed if is_query else model.embed
        sparse_vecs = list(fn(list(texts), batch_size=self.batch_size))
        return [
            models.SparseVector(
                indices=[int(i) for i in sv.indices.tolist()],
                values=[float(v) for v in sv.values.tolist()],
            )
            for sv in sparse_vecs
        ]

    def embed_documents(self, texts: Sequence[str]) -> HybridEmbeddings:
        """Generate both dense and BM25 sparse vectors for document chunks."""
        return HybridEmbeddings(
            dense=self.embed_dense(texts, is_query=False),
            sparse=self.embed_sparse(texts, is_query=False),
        )

    def embed_query(self, query: str) -> tuple[list[float], models.SparseVector]:
        """Generate both dense and BM25 sparse vectors for a single search query."""
        dense = self.embed_dense([query], is_query=True)[0]
        sparse = self.embed_sparse([query], is_query=True)[0]
        return dense, sparse


_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER_INSTANCE: EmbeddingProvider | None = None


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Return lazily initialized singleton EmbeddingProvider."""
    global _EMBEDDER_INSTANCE
    if _EMBEDDER_INSTANCE is None:
        with _EMBEDDER_LOCK:
            if _EMBEDDER_INSTANCE is None:
                cfg = settings or get_settings()
                _EMBEDDER_INSTANCE = EmbeddingProvider(
                    dense_model_name=cfg.dense_embedding_model,
                    sparse_model_name=cfg.sparse_embedding_model,
                    cache_dir=cfg.embedding_cache_dir,
                    batch_size=cfg.embedding_batch_size,
                )
    return _EMBEDDER_INSTANCE


def reset_embedding_provider() -> None:
    """Reset the singleton embedder (for tests)."""
    global _EMBEDDER_INSTANCE
    _EMBEDDER_INSTANCE = None
