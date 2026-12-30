"""Token, cost, and latency budget evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def evaluate_budget(
    records: Sequence[dict[str, Any]],
    *,
    max_avg_latency_ms: float = 8000.0,
    max_p95_latency_ms: float = 15000.0,
    max_tokens_per_query: int = 6000,
    max_cost_per_query_usd: float | None = None,
) -> dict[str, Any]:
    """Evaluate query latency, token usage, and USD cost against CI budgets."""
    if not records:
        return {
            "count": 0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_tokens": 0.0,
            "max_tokens": 0,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
            "avg_cost_usd": 0.0,
            "violations": [],
            "passed": True,
        }

    latencies = [float(r.get("latency_ms", 0.0)) for r in records]
    tokens = [int(r.get("total_tokens", 0)) for r in records]
    costs = [float(r.get("estimated_cost_usd", 0.0)) for r in records]

    avg_lat = round(sum(latencies) / len(latencies), 2)
    p50_lat = _percentile(latencies, 50)
    p95_lat = _percentile(latencies, 95)
    avg_tok = round(sum(tokens) / len(tokens), 2)
    max_tok = max(tokens)
    total_tok = sum(tokens)
    total_cost = round(sum(costs), 6)
    avg_cost = round(total_cost / len(costs), 6)

    violations: list[str] = []
    if avg_lat > max_avg_latency_ms:
        violations.append(f"avg_latency_ms {avg_lat} > budget {max_avg_latency_ms}")
    if p95_lat > max_p95_latency_ms:
        violations.append(f"p95_latency_ms {p95_lat} > budget {max_p95_latency_ms}")
    if avg_tok > max_tokens_per_query:
        violations.append(f"avg_tokens {avg_tok} > budget {max_tokens_per_query}")
    if max_cost_per_query_usd is not None and avg_cost > max_cost_per_query_usd:
        violations.append(f"avg_cost_usd {avg_cost} > budget {max_cost_per_query_usd}")

    return {
        "count": len(records),
        "avg_latency_ms": avg_lat,
        "p50_latency_ms": p50_lat,
        "p95_latency_ms": p95_lat,
        "avg_tokens": avg_tok,
        "max_tokens": max_tok,
        "total_tokens": total_tok,
        "total_cost_usd": total_cost,
        "avg_cost_usd": avg_cost,
        "violations": violations,
        "passed": len(violations) == 0,
    }
