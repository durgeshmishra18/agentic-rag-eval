"""Shared pytest fixtures: deterministic fake embedder, reranker, LLM, and in-memory Qdrant."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from qdrant_client import models

from src.config import Settings
from src.ingestion.embeddings import HybridEmbeddings
from src.ingestion.qdrant_store import QdrantHybridStore
from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse, LLMUsage
from src.retrieval.models import RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")


class DeterministicTestEmbedder:
    """Fast deterministic 384-dim dense + sparse BM25-like embedder for unit tests."""

    dim = 384

    def _hash_token(self, token: str) -> int:
        return int(hashlib.blake2b(token.encode("utf-8"), digest_size=4).hexdigest(), 16)

    def _dense_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower()) or ["empty"]
        for tok in tokens:
            idx = self._hash_token(tok) % self.dim
            sign = 1.0 if (self._hash_token(f"s:{tok}") % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _sparse_one(self, text: str) -> models.SparseVector:
        tokens = _TOKEN_RE.findall(text.lower())
        counts = Counter(tokens)
        by_idx: dict[int, float] = {}
        for tok, freq in counts.items():
            idx = self._hash_token(f"sp:{tok}") % 100_000
            by_idx[idx] = by_idx.get(idx, 0.0) + float(freq)
        indices = sorted(by_idx.keys())
        values = [by_idx[i] for i in indices]
        return models.SparseVector(indices=indices, values=values)

    def embed_dense(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        return [self._dense_one(t) for t in texts]

    def embed_sparse(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
    ) -> list[models.SparseVector]:
        return [self._sparse_one(t) for t in texts]

    def embed_documents(self, texts: Sequence[str]) -> HybridEmbeddings:
        return HybridEmbeddings(
            dense=self.embed_dense(texts),
            sparse=self.embed_sparse(texts),
        )

    def embed_query(self, query: str) -> tuple[list[float], models.SparseVector]:
        return self._dense_one(query), self._sparse_one(query)


class DeterministicTestReranker(CrossEncoderReranker):
    """Token-overlap reranker avoiding heavy model downloads during unit tests."""

    def __init__(self) -> None:
        super().__init__(model_name="test-reranker", backend="fastembed", normalize_scores=False)

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        scores: list[float] = []
        for doc in documents:
            d_tokens = set(_TOKEN_RE.findall(doc.lower()))
            overlap = len(q_tokens & d_tokens)
            scores.append(round(overlap / max(1, len(q_tokens)), 4))
        return scores

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        return super().rerank(query, chunks, top_k=top_k, min_score=min_score)


class ScriptedFakeLLM(BaseLLMClient):
    """Deterministic fake LLM returning scripted JSON payloads per schema name."""

    provider = "fake"

    def __init__(
        self,
        handler: Callable[[str | None, Sequence[LLMMessage], int], str],
        *,
        model: str = "fake-model",
        prompt_tokens: int = 120,
        completion_tokens: int = 40,
    ) -> None:
        super().__init__(model=model, timeout_seconds=5.0, max_retries=2)
        self._handler = handler
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.calls: list[tuple[str | None, list[LLMMessage]]] = []

    async def _call_provider(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_output_tokens: int,
        json_schema: dict[str, Any] | None = None,
        schema_name: str | None = None,
    ) -> LLMResponse[Any]:
        attempt = sum(1 for name, _ in self.calls if name == schema_name)
        self.calls.append((schema_name, list(messages)))
        content = self._handler(schema_name, messages, attempt)
        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            usage=LLMUsage.from_counts(
                self.model, self._prompt_tokens, self._completion_tokens
            ),
            latency_ms=5.0,
        )


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    return Settings(
        app_env="test",
        qdrant_mode="memory",
        qdrant_collection_name="test_docs",
        otel_enabled=False,
        log_json=False,
        reranker_enabled=True,
        max_rewrite_retries=2,
        relevance_threshold=0.45,
        min_grounded_coverage=0.60,
        citation_min_quote_similarity=0.85,
        database_url=f"sqlite:///{tmp_path / 'test_app.db'}",
        upload_storage_dir=str(tmp_path / "uploads"),
        jwt_secret_key="test-secret-key-for-unit-tests-only-32bytes",
        rate_limit_enabled=False,
    )


@pytest.fixture
def memory_store(test_settings: Settings) -> QdrantHybridStore:
    store = QdrantHybridStore(
        mode="memory",
        collection_name=test_settings.qdrant_collection_name,
        dense_dim=test_settings.dense_vector_dim,
    )
    store.ensure_collection()
    return store


@pytest.fixture
def fake_embedder() -> DeterministicTestEmbedder:
    return DeterministicTestEmbedder()


@pytest.fixture
def fake_reranker() -> DeterministicTestReranker:
    return DeterministicTestReranker()
