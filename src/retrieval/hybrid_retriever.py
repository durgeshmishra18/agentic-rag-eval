"""Hybrid Retriever: Qdrant dense + BM25 sparse + native RRF + Cross-Encoder reranking."""

from __future__ import annotations

import asyncio
import time

from qdrant_client import models

from src.config import Settings, get_settings
from src.ingestion.embeddings import EmbeddingProvider, get_embedding_provider
from src.ingestion.qdrant_store import QdrantHybridStore
from src.observability.tracing import traced_span
from src.retrieval.filters import build_qdrant_filter
from src.retrieval.models import RetrievalFilter, RetrievalMode, RetrievalResult, RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker, get_reranker


def _scored_point_to_chunk(point: models.ScoredPoint, rank: int) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", point.id)),
        doc_id=str(payload.get("doc_id", "")),
        source=str(payload.get("source", "")),
        title=str(payload.get("title", "")),
        file_type=str(payload.get("file_type", "")),
        section=str(payload.get("section", "")),
        page_number=payload.get("page_number"),
        chunk_index=int(payload.get("chunk_index", 0)),
        text=str(payload.get("text", "")),
        retrieval_score=round(float(point.score), 6),
        rank=rank,
        metadata=payload.get("metadata") or {},
    )


class HybridRetriever:
    """Executes dense, sparse, or RRF hybrid retrieval with optional cross-encoder reranking."""

    def __init__(
        self,
        store: QdrantHybridStore,
        embedder: EmbeddingProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_provider(self.settings)
        self.reranker = reranker

    def _get_reranker(self) -> CrossEncoderReranker:
        if self.reranker is None:
            self.reranker = get_reranker(self.settings)
        return self.reranker

    def retrieve_sync(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        prefetch_limit: int | None = None,
        rrf_top_k: int | None = None,
        top_k: int | None = None,
        use_reranker: bool | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        """Synchronously retrieve and optionally rerank chunks for a query."""
        total_start = time.perf_counter()
        p_limit = prefetch_limit if prefetch_limit is not None else self.settings.prefetch_limit
        fusion_k = rrf_top_k if rrf_top_k is not None else self.settings.rrf_top_k
        final_k = top_k if top_k is not None else self.settings.reranker_top_k
        should_rerank = (
            self.settings.reranker_enabled if use_reranker is None else use_reranker
        )

        q_filter = build_qdrant_filter(retrieval_filter)

        with traced_span(
            "retrieval.retrieve",
            attributes={
                "retrieval.mode": mode,
                "retrieval.prefetch_limit": p_limit,
                "retrieval.use_reranker": should_rerank,
                "retrieval.top_k": final_k,
            },
        ) as span:
            # 1. Embed query
            embed_start = time.perf_counter()
            dense_vec = None
            sparse_vec = None
            if mode == "hybrid":
                dense_vec, sparse_vec = self.embedder.embed_query(query)
            elif mode == "dense":
                dense_vec = self.embedder.embed_dense([query], is_query=True)[0]
            else:
                sparse_vec = self.embedder.embed_sparse([query], is_query=True)[0]
            embed_ms = (time.perf_counter() - embed_start) * 1000.0

            # 2. Vector / RRF search
            search_start = time.perf_counter()
            if mode == "hybrid":
                assert dense_vec is not None and sparse_vec is not None
                points = self.store.hybrid_search(
                    dense_vector=dense_vec,
                    sparse_vector=sparse_vec,
                    prefetch_limit=p_limit,
                    top_k=fusion_k if should_rerank else final_k,
                    query_filter=q_filter,
                )
            elif mode == "dense":
                assert dense_vec is not None
                points = self.store.dense_search(
                    dense_vector=dense_vec,
                    top_k=fusion_k if should_rerank else final_k,
                    query_filter=q_filter,
                )
            else:
                assert sparse_vec is not None
                points = self.store.sparse_search(
                    sparse_vector=sparse_vec,
                    top_k=fusion_k if should_rerank else final_k,
                    query_filter=q_filter,
                )
            search_ms = (time.perf_counter() - search_start) * 1000.0

            candidates = [
                _scored_point_to_chunk(pt, idx) for idx, pt in enumerate(points, start=1)
            ]

            # 3. Optional Cross-Encoder reranking
            rerank_ms = 0.0
            did_rerank = False
            final_chunks = candidates
            if should_rerank and candidates:
                rerank_start = time.perf_counter()
                reranker = self._get_reranker()
                final_chunks = reranker.rerank(
                    query,
                    candidates,
                    top_k=final_k,
                    min_score=self.settings.reranker_min_score,
                )
                rerank_ms = (time.perf_counter() - rerank_start) * 1000.0
                did_rerank = True
            else:
                final_chunks = candidates[:final_k]

            total_ms = (time.perf_counter() - total_start) * 1000.0
            span.set_attribute("retrieval.candidates_count", len(candidates))
            span.set_attribute("retrieval.returned_count", len(final_chunks))
            span.set_attribute("retrieval.total_latency_ms", round(total_ms, 2))

            return RetrievalResult(
                query=query,
                mode=mode,
                reranked=did_rerank,
                candidates_considered=len(candidates),
                chunks=final_chunks,
                embed_latency_ms=round(embed_ms, 2),
                search_latency_ms=round(search_ms, 2),
                rerank_latency_ms=round(rerank_ms, 2),
                total_latency_ms=round(total_ms, 2),
            )

    async def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        prefetch_limit: int | None = None,
        rrf_top_k: int | None = None,
        top_k: int | None = None,
        use_reranker: bool | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        """Async wrapper executing retrieval off the event loop."""
        return await asyncio.to_thread(
            self.retrieve_sync,
            query,
            mode=mode,
            prefetch_limit=prefetch_limit,
            rrf_top_k=rrf_top_k,
            top_k=top_k,
            use_reranker=use_reranker,
            retrieval_filter=retrieval_filter,
        )
