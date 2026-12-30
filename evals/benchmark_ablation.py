"""Retrieval ablation benchmark comparing Dense, BM25 Sparse, Hybrid RRF, and Hybrid+Rerank."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.qdrant_store import QdrantHybridStore
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievalMode


def _ndcg_at_k(ranked_sources: list[str], expected_sources: set[str], k: int) -> float:
    if not expected_sources:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for idx, src in enumerate(ranked_sources[:k], start=1):
        if src in expected_sources and src not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(src)
    ideal_hits = min(len(expected_sources), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _score_arm(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    *,
    arm_name: str,
    mode: RetrievalMode,
    use_reranker: bool,
    top_k: int,
) -> dict[str, Any]:
    hit_rates: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []

    for row in queries:
        expected = set(row.get("expected_sources") or [])
        if not expected:
            continue
        res = retriever.retrieve_sync(
            row["query"],
            mode=mode,
            top_k=top_k,
            use_reranker=use_reranker,
        )
        latencies.append(res.total_latency_ms)
        ranked_sources = [c.source for c in res.chunks]
        matched = expected.intersection(ranked_sources[:top_k])

        hit_rates.append(1.0 if matched else 0.0)
        recalls.append(len(matched) / len(expected))
        ndcgs.append(_ndcg_at_k(ranked_sources, expected, top_k))

        rr = 0.0
        for rank, src in enumerate(ranked_sources[:top_k], start=1):
            if src in expected:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    n = len(hit_rates) or 1
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0

    return {
        "arm": arm_name,
        "mode": mode,
        "reranker": use_reranker,
        "queries": len(hit_rates),
        f"hit_rate@{top_k}": round(sum(hit_rates) / n, 4),
        f"recall@{top_k}": round(sum(recalls) / n, 4),
        f"mrr@{top_k}": round(sum(mrrs) / n, 4),
        f"ndcg@{top_k}": round(sum(ndcgs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": round(p95, 2),
    }


def run_ablation_benchmark(
    *,
    dataset_path: Path = Path("evals/datasets/smoke_v1.jsonl"),
    docs_dir: Path = Path("data/documents"),
    top_k: int = 5,
    output_path: Path | None = Path("evals/results/ablation_report.json"),
    include_reranker: bool = True,
    qdrant_mode: str = "memory",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run retrieval ablation comparing dense, BM25 sparse, hybrid RRF, and hybrid+rerank."""
    cfg = (settings or get_settings()).model_copy(update={"qdrant_mode": qdrant_mode})
    store = QdrantHybridStore.from_settings(cfg)
    if docs_dir.exists() and store.collection_stats()["points_count"] == 0:
        DocumentIngestionService(store=store, settings=cfg).ingest_directory(docs_dir)

    retriever = HybridRetriever(store=store, settings=cfg)

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [r for r in rows if not r.get("should_refuse", False)]

    arms: list[tuple[str, RetrievalMode, bool]] = [
        ("dense_only", "dense", False),
        ("sparse_only", "sparse", False),
        ("hybrid_rrf", "hybrid", False),
    ]
    if include_reranker:
        arms.append(("hybrid_rrf_rerank", "hybrid", True))

    results = [
        _score_arm(
            retriever,
            answerable,
            arm_name=name,
            mode=mode,
            use_reranker=rerank,
            top_k=top_k,
        )
        for name, mode, rerank in arms
    ]

    report = {
        "dataset": str(dataset_path),
        "queries_evaluated": len(answerable),
        "top_k": top_k,
        "arms": results,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print markdown summary table
    print(f"\n| Arm | Hit@{top_k} | Recall@{top_k} | MRR@{top_k} | NDCG@{top_k} | Avg ms | P95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['arm']} | {r[f'hit_rate@{top_k}']:.4f} | {r[f'recall@{top_k}']:.4f} | "
            f"{r[f'mrr@{top_k}']:.4f} | {r[f'ndcg@{top_k}']:.4f} | "
            f"{r['avg_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} |"
        )
    return report


if __name__ == "__main__":
    run_ablation_benchmark()
