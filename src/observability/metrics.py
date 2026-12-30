"""Thread-safe in-memory service metrics collector for observability endpoints."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


@dataclass
class ServiceMetrics:
    """Collects latency histograms, token/cost totals, and agent outcome counters."""

    max_samples: int = 1000
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    total_queries: int = 0
    total_errors: int = 0
    total_refusals: int = 0
    total_rewrites: int = 0
    total_multi_hop: int = 0
    total_verified_claims: int = 0
    total_rejected_claims: int = 0
    total_documents_ingested: int = 0
    total_chunks_ingested: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    _query_latencies_ms: deque[float] = field(init=False, repr=False)
    _retrieval_latencies_ms: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._query_latencies_ms = deque(maxlen=self.max_samples)
        self._retrieval_latencies_ms = deque(maxlen=self.max_samples)

    def record_query(
        self,
        *,
        latency_ms: float,
        retrieval_latency_ms: float = 0.0,
        refused: bool = False,
        rewrite_count: int = 0,
        is_multi_hop: bool = False,
        verified_claims: int = 0,
        rejected_claims: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self.total_queries += 1
            self._query_latencies_ms.append(latency_ms)
            if retrieval_latency_ms > 0:
                self._retrieval_latencies_ms.append(retrieval_latency_ms)
            if refused:
                self.total_refusals += 1
            self.total_rewrites += rewrite_count
            if is_multi_hop:
                self.total_multi_hop += 1
            self.total_verified_claims += verified_claims
            self.total_rejected_claims += rejected_claims
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_cost_usd = round(self.total_cost_usd + cost_usd, 8)

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_ingestion(self, *, documents: int = 1, chunks: int = 0) -> None:
        with self._lock:
            self.total_documents_ingested += documents
            self.total_chunks_ingested += chunks

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            q_lat = list(self._query_latencies_ms)
            r_lat = list(self._retrieval_latencies_ms)
            total_claims = self.total_verified_claims + self.total_rejected_claims
            return {
                "queries": {
                    "total": self.total_queries,
                    "errors": self.total_errors,
                    "refusals": self.total_refusals,
                    "refusal_rate": round(self.total_refusals / self.total_queries, 4)
                    if self.total_queries
                    else 0.0,
                    "rewrites_total": self.total_rewrites,
                    "multi_hop_total": self.total_multi_hop,
                },
                "claims": {
                    "verified": self.total_verified_claims,
                    "rejected": self.total_rejected_claims,
                    "verification_pass_rate": round(self.total_verified_claims / total_claims, 4)
                    if total_claims
                    else 1.0,
                },
                "latency_ms": {
                    "query_avg": round(sum(q_lat) / len(q_lat), 2) if q_lat else 0.0,
                    "query_p50": _percentile(q_lat, 50),
                    "query_p95": _percentile(q_lat, 95),
                    "retrieval_avg": round(sum(r_lat) / len(r_lat), 2) if r_lat else 0.0,
                    "retrieval_p95": _percentile(r_lat, 95),
                },
                "tokens": {
                    "prompt_total": self.total_prompt_tokens,
                    "completion_total": self.total_completion_tokens,
                    "total": self.total_prompt_tokens + self.total_completion_tokens,
                    "estimated_cost_usd": self.total_cost_usd,
                },
                "ingestion": {
                    "documents_total": self.total_documents_ingested,
                    "chunks_total": self.total_chunks_ingested,
                },
            }


_METRICS = ServiceMetrics()


def get_service_metrics() -> ServiceMetrics:
    """Return global ServiceMetrics instance."""
    return _METRICS
