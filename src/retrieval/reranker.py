"""Singleton lazy-loaded Cross-Encoder reranker supporting BAAI/bge-reranker-base."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence

from src.config import Settings, get_settings
from src.observability.logging import get_logger
from src.retrieval.models import RetrievedChunk

logger = get_logger(__name__)


def _sigmoid(score: float) -> float:
    """Normalize raw cross-encoder logits into [0, 1] safely."""
    if score >= 0:
        z = math.exp(-min(score, 50.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(score, -50.0))
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Lazy-loaded singleton cross-encoder reranker (FastEmbed ONNX or sentence-transformers)."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-base",
        backend: str = "auto",
        device: str = "cpu",
        cache_dir: str | None = None,
        normalize_scores: bool = True,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.cache_dir = cache_dir
        self.normalize_scores = normalize_scores
        self._model = None
        self._resolved_backend: str | None = None
        self._lock = threading.Lock()

    def _resolve_backend(self) -> str:
        if self.backend in {"fastembed", "sentence_transformers"}:
            return self.backend
        # Prefer sentence-transformers on CUDA/MPS; FastEmbed ONNX on CPU
        if self.device in {"cuda", "mps"}:
            try:
                import sentence_transformers  # noqa: F401

                return "sentence_transformers"
            except ImportError:
                pass
        return "fastembed"

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    chosen = self._resolve_backend()
                    self._resolved_backend = chosen
                    logger.info(
                        "loading_reranker_model",
                        extra={
                            "model": self.model_name,
                            "backend": chosen,
                            "device": self.device,
                        },
                    )
                    if chosen == "sentence_transformers":
                        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

                        self._model = CrossEncoder(self.model_name, device=self.device)
                    else:
                        from fastembed.rerank.cross_encoder import TextCrossEncoder

                        kwargs = {"model_name": self.model_name}
                        if self.cache_dir:
                            kwargs["cache_dir"] = self.cache_dir
                        self._model = TextCrossEncoder(**kwargs)
        return self._model

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        """Compute cross-encoder relevance scores for (query, doc) pairs."""
        if not documents:
            return []
        model = self._load_model()
        if self._resolved_backend == "sentence_transformers":
            raw_scores = model.predict([(query, doc) for doc in documents])
            scores = [float(s) for s in raw_scores]
        else:
            scores = [float(s) for s in model.rerank(query, list(documents))]

        if self.normalize_scores:
            return [round(_sigmoid(s), 6) for s in scores]
        return [round(s, 6) for s in scores]

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved candidate chunks and return top_k sorted by rerank_score."""
        if not chunks:
            return []

        scores = self.score_pairs(query, [c.text for c in chunks])
        scored: list[RetrievedChunk] = []
        for chunk, score in zip(chunks, scores, strict=True):
            updated = chunk.model_copy(update={"rerank_score": score})
            if score >= min_score:
                scored.append(updated)

        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        top = scored[:top_k]
        return [
            chunk.model_copy(update={"rank": idx}) for idx, chunk in enumerate(top, start=1)
        ]


_RERANKER_LOCK = threading.Lock()
_RERANKER_INSTANCE: CrossEncoderReranker | None = None


def get_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    """Return singleton lazy-loaded CrossEncoderReranker."""
    global _RERANKER_INSTANCE
    if _RERANKER_INSTANCE is None:
        with _RERANKER_LOCK:
            if _RERANKER_INSTANCE is None:
                cfg = settings or get_settings()
                _RERANKER_INSTANCE = CrossEncoderReranker(
                    model_name=cfg.reranker_model,
                    backend=cfg.reranker_backend,
                    device=cfg.reranker_device,
                    cache_dir=cfg.embedding_cache_dir,
                )
    return _RERANKER_INSTANCE


def reset_reranker() -> None:
    """Reset the singleton reranker (for tests)."""
    global _RERANKER_INSTANCE
    _RERANKER_INSTANCE = None
