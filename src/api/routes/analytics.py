"""User-scoped analytics, evaluation summary, and non-secret system configuration routes."""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import select

from src.api.auth import CurrentUserDep, DbDep
from src.api.dependencies import AppContainer, get_container
from src.db.models import DocumentRecord, EvaluationExperiment, QueryRecord

router = APIRouter(prefix="/v1", tags=["analytics"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


@router.get("/system/config")
async def get_public_system_config(container: ContainerDep) -> dict[str, Any]:
    """Return non-secret runtime configuration flags for UI display."""
    cfg = container.settings
    return {
        "app_name": cfg.app_name,
        "environment": cfg.app_env,
        "llm_provider": cfg.llm_provider,
        "llm_model": cfg.llm_model,
        "llm_key_configured": bool(
            (cfg.llm_provider == "gemini" and cfg.gemini_api_key)
            or (cfg.llm_provider == "groq" and cfg.groq_api_key)
            or (cfg.llm_provider == "openai" and cfg.openai_api_key)
            or cfg.llm_provider == "ollama"
        ),
        "qdrant_mode": cfg.qdrant_mode,
        "dense_embedding_model": cfg.dense_embedding_model,
        "sparse_embedding_model": cfg.sparse_embedding_model,
        "reranker_enabled": cfg.reranker_enabled,
        "reranker_model": cfg.reranker_model,
        "supported_extensions": cfg.supported_extensions,
        "max_upload_mb": cfg.max_upload_mb,
        "default_chunk_size_tokens": cfg.chunk_size_tokens,
        "default_chunk_overlap_tokens": cfg.chunk_overlap_tokens,
        "max_rewrite_retries": cfg.max_rewrite_retries,
        "otel_enabled": cfg.otel_enabled,
    }


@router.get("/analytics/overview")
async def get_analytics_overview(
    current_user: CurrentUserDep,
    db: DbDep,
) -> dict[str, Any]:
    """Return comprehensive user-scoped KPIs separating automated and manual metrics."""
    docs = db.scalars(
        select(DocumentRecord)
        .where(DocumentRecord.owner_id == current_user.id)
        .order_by(DocumentRecord.created_at.desc())
    ).all()
    queries = db.scalars(
        select(QueryRecord)
        .where(QueryRecord.owner_id == current_user.id)
        .order_by(QueryRecord.created_at.desc())
    ).all()
    experiments = db.scalars(
        select(EvaluationExperiment)
        .where(EvaluationExperiment.owner_id == current_user.id)
        .order_by(EvaluationExperiment.created_at.desc())
    ).all()

    indexed_docs = [d for d in docs if d.status == "indexed"]
    failed_docs = [d for d in docs if d.status == "failed"]
    total_chunks = sum(d.chunk_count for d in indexed_docs)

    completed_queries = [q for q in queries if q.status == "completed"]
    failed_queries = [q for q in queries if q.status != "completed"]
    latencies = [q.total_latency_ms for q in completed_queries if q.total_latency_ms > 0]
    ret_latencies = [q.retrieval_latency_ms for q in completed_queries if q.retrieval_latency_ms > 0]

    total_verified = sum(q.verified_claims for q in completed_queries)
    total_rejected = sum(q.rejected_claims for q in completed_queries)
    total_claims = total_verified + total_rejected

    refusals = sum(1 for q in completed_queries if q.refused)
    multi_hop_count = sum(1 for q in completed_queries if q.is_multi_hop)
    rewrites_total = sum(q.rewrite_count for q in completed_queries)

    prompt_tokens = sum(q.prompt_tokens for q in completed_queries)
    completion_tokens = sum(q.completion_tokens for q in completed_queries)
    total_tokens = sum(q.total_tokens for q in completed_queries)
    total_cost_usd = round(sum(q.estimated_cost_usd for q in completed_queries), 6)

    # Route distribution
    route_counts: dict[str, int] = defaultdict(int)
    for q in completed_queries:
        route_counts[q.route] += 1

    # Retrieval mode distribution
    mode_counts: dict[str, int] = defaultdict(int)
    for q in completed_queries:
        mode_counts[q.retrieval_mode] += 1

    # Daily time series (last 14 active dates)
    daily: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"queries": 0, "tokens": 0, "cost_usd": 0.0, "lat_sum": 0.0, "refusals": 0}
    )
    for q in completed_queries:
        day = q.created_at.strftime("%Y-%m-%d")
        daily[day]["queries"] += 1
        daily[day]["tokens"] += q.total_tokens
        daily[day]["cost_usd"] += q.estimated_cost_usd
        daily[day]["lat_sum"] += q.total_latency_ms
        if q.refused:
            daily[day]["refusals"] += 1
    time_series = [
        {
            "date": day,
            "queries": bucket["queries"],
            "tokens": bucket["tokens"],
            "cost_usd": round(bucket["cost_usd"], 6),
            "avg_latency_ms": round(bucket["lat_sum"] / bucket["queries"], 2)
            if bucket["queries"]
            else 0.0,
            "refusals": bucket["refusals"],
        }
        for day, bucket in sorted(daily.items())[-14:]
    ]

    # Manual / human evaluation aggregates (explicitly separated from automated metrics)
    rated = [q for q in completed_queries if q.human_rating is not None]
    thumbs_up = sum(1 for q in rated if q.human_rating == 1)
    thumbs_down = sum(1 for q in rated if q.human_rating == -1)
    faith_vals = [q.human_faithfulness for q in completed_queries if q.human_faithfulness is not None]
    rel_vals = [
        q.human_answer_relevance for q in completed_queries if q.human_answer_relevance is not None
    ]

    # Latest completed experiment summary for retrieval performance indicators
    latest_exp_summary = None
    for exp in experiments:
        if exp.status == "completed" and exp.arms:
            latest_exp_summary = {
                "id": exp.id,
                "name": exp.name,
                "dataset_name": exp.dataset_name,
                "top_k": exp.top_k,
                "queries_evaluated": exp.queries_evaluated,
                "arms": [
                    {
                        "arm_name": a.arm_name,
                        "hit_rate_at_k": a.hit_rate_at_k,
                        "recall_at_k": a.recall_at_k,
                        "precision_at_k": a.precision_at_k,
                        "mrr_at_k": a.mrr_at_k,
                        "ndcg_at_k": a.ndcg_at_k,
                        "avg_latency_ms": a.avg_latency_ms,
                        "p95_latency_ms": a.p95_latency_ms,
                    }
                    for a in exp.arms
                ],
            }
            break

    return {
        "kpis": {
            "total_documents": len(docs),
            "indexed_documents": len(indexed_docs),
            "failed_documents": len(failed_docs),
            "total_chunks": total_chunks,
            "total_queries": len(queries),
            "completed_queries": len(completed_queries),
            "failed_queries": len(failed_queries),
            "total_experiments": len(experiments),
        },
        "automated_metrics": {
            "citation_accuracy": round(total_verified / total_claims, 4) if total_claims else None,
            "verified_claims": total_verified,
            "rejected_claims": total_rejected,
            "refusal_count": refusals,
            "refusal_rate": round(refusals / len(completed_queries), 4) if completed_queries else 0.0,
            "multi_hop_count": multi_hop_count,
            "total_rewrites": rewrites_total,
            "avg_relevance_score": round(
                sum(q.relevance_score for q in completed_queries) / len(completed_queries), 4
            )
            if completed_queries
            else None,
            "latest_retrieval_benchmark": latest_exp_summary,
        },
        "manual_metrics": {
            "rated_queries": len(rated),
            "thumbs_up": thumbs_up,
            "thumbs_down": thumbs_down,
            "approval_rate": round(thumbs_up / len(rated), 4) if rated else None,
            "avg_human_faithfulness": round(sum(faith_vals) / len(faith_vals), 4)
            if faith_vals
            else None,
            "avg_human_answer_relevance": round(sum(rel_vals) / len(rel_vals), 4)
            if rel_vals
            else None,
        },
        "operational_metrics": {
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "avg_retrieval_latency_ms": round(sum(ret_latencies) / len(ret_latencies), 2)
            if ret_latencies
            else 0.0,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": total_cost_usd,
        },
        "route_distribution": [
            {"route": k, "count": v} for k, v in sorted(route_counts.items())
        ],
        "mode_distribution": [
            {"mode": k, "count": v} for k, v in sorted(mode_counts.items())
        ],
        "time_series": time_series,
        "recent_queries": [
            {
                "id": q.id,
                "query": q.query_text,
                "route": q.route,
                "refused": q.refused,
                "citation_accuracy": q.citation_accuracy,
                "total_latency_ms": q.total_latency_ms,
                "total_tokens": q.total_tokens,
                "status": q.status,
                "created_at": q.created_at,
            }
            for q in queries[:8]
        ],
        "recent_documents": [
            {
                "id": d.id,
                "doc_id": d.doc_id,
                "filename": d.filename,
                "file_type": d.file_type,
                "chunk_count": d.chunk_count,
                "status": d.status,
                "created_at": d.created_at,
            }
            for d in docs[:8]
        ],
    }
