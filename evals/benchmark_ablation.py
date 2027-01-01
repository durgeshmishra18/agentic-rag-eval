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
    capture_per_query: bool = False,
) -> dict[str, Any]:
    hit_rates: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []
    embed_lats: list[float] = []
    search_lats: list[float] = []
    rerank_lats: list[float] = []
    per_query: list[dict[str, Any]] = []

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
        embed_lats.append(res.embed_latency_ms)
        search_lats.append(res.search_latency_ms)
        rerank_lats.append(res.rerank_latency_ms)

        ranked_sources = [c.source for c in res.chunks[:top_k]]
        matched = expected.intersection(ranked_sources)
        hit = 1.0 if matched else 0.0
        recall = len(matched) / len(expected)
        # Precision@K counts relevant unique chunks or matched relevant slots / top_k
        relevant_slots = sum(1 for src in ranked_sources if src in expected)
        precision = relevant_slots / top_k if top_k > 0 else 0.0
        ndcg = _ndcg_at_k(ranked_sources, expected, top_k)

        rr = 0.0
        for rank, src in enumerate(ranked_sources, start=1):
            if src in expected:
                rr = 1.0 / rank
                break

        hit_rates.append(hit)
        recalls.append(recall)
        precisions.append(precision)
        ndcgs.append(ndcg)
        mrrs.append(rr)

        if capture_per_query:
            per_query.append(
                {
                    "id": row.get("id", ""),
                    "query": row["query"],
                    "expected_sources": sorted(expected),
                    "retrieved_sources": ranked_sources,
                    "hit": hit,
                    "recall": round(recall, 4),
                    "precision": round(precision, 4),
                    "mrr": round(rr, 4),
                    "ndcg": round(ndcg, 4),
                    "latency_ms": round(res.total_latency_ms, 2),
                }
            )

    n = len(hit_rates) or 1
    sorted_lat = sorted(latencies)
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0

    payload: dict[str, Any] = {
        "arm": arm_name,
        "mode": mode,
        "reranker": use_reranker,
        "queries": len(hit_rates),
        f"hit_rate@{top_k}": round(sum(hit_rates) / n, 4),
        f"recall@{top_k}": round(sum(recalls) / n, 4),
        f"precision@{top_k}": round(sum(precisions) / n, 4),
        f"mrr@{top_k}": round(sum(mrrs) / n, 4),
        f"ndcg@{top_k}": round(sum(ndcgs) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p95_latency_ms": round(p95, 2),
        "avg_embed_ms": round(sum(embed_lats) / n, 2),
        "avg_search_ms": round(sum(search_lats) / n, 2),
        "avg_rerank_ms": round(sum(rerank_lats) / n, 2),
    }
    if capture_per_query:
        payload["per_query"] = per_query
    return payload


def run_ablation_with_retriever(
    retriever: HybridRetriever,
    rows: list[dict[str, Any]],
    *,
    dataset_name: str,
    top_k: int = 5,
    include_reranker: bool = True,
    capture_per_query: bool = False,
) -> dict[str, Any]:
    """Run standardized multi-arm retrieval ablation against an existing HybridRetriever."""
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
            capture_per_query=capture_per_query,
        )
        for name, mode, rerank in arms
    ]
    return {
        "dataset": dataset_name,
        "queries_evaluated": len(answerable),
        "top_k": top_k,
        "arms": results,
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
    report = run_ablation_with_retriever(
        retriever,
        rows,
        dataset_name=str(dataset_path),
        top_k=top_k,
        include_reranker=include_reranker,
    )
    results = report["arms"]
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print markdown summary table
    print(
        f"\n| Arm | Hit@{top_k} | Recall@{top_k} | Precision@{top_k} | MRR@{top_k} | NDCG@{top_k} | Avg ms | P95 ms |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['arm']} | {r[f'hit_rate@{top_k}']:.4f} | {r[f'recall@{top_k}']:.4f} | "
            f"{r[f'precision@{top_k}']:.4f} | {r[f'mrr@{top_k}']:.4f} | {r[f'ndcg@{top_k}']:.4f} | "
            f"{r['avg_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} |"
        )
    return report


if __name__ == "__main__":
    run_ablation_benchmark()
