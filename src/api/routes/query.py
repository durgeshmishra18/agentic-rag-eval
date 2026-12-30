"""Retrieval and self-correcting Agentic RAG query endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from opentelemetry import trace

from src.agent.state import VerificationReport
from src.api.dependencies import AppContainer, get_container
from src.api.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    UsageSummary,
)
from src.llm.base import LLMConfigurationError, LLMError
from src.observability.logging import get_logger
from src.observability.metrics import get_service_metrics

logger = get_logger(__name__)
router = APIRouter(prefix="/v1", tags=["rag"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(
    request: RetrieveRequest,
    container: ContainerDep,
) -> RetrieveResponse:
    """Direct hybrid (dense + BM25 + RRF) / dense / sparse retrieval endpoint."""
    result = await container.get_retriever().retrieve(
        request.query,
        mode=request.mode,
        prefetch_limit=request.prefetch_limit,
        top_k=request.top_k,
        use_reranker=request.use_reranker,
        retrieval_filter=request.filters,
    )
    return RetrieveResponse(
        query=result.query,
        mode=result.mode,
        reranked=result.reranked,
        candidates_considered=result.candidates_considered,
        chunks=result.chunks,
        embed_latency_ms=result.embed_latency_ms,
        search_latency_ms=result.search_latency_ms,
        rerank_latency_ms=result.rerank_latency_ms,
        total_latency_ms=result.total_latency_ms,
    )


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    container: ContainerDep,
) -> QueryResponse:
    """Execute the full LangGraph Agentic RAG pipeline with deterministic citation verification."""
    try:
        runner = container.get_agent_runner()
        state = await runner.run(
            request.query,
            retrieval_filter=request.filters,
            retrieval_mode=request.mode,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            max_retries=request.max_retries,
        )
    except LLMConfigurationError as exc:
        get_service_metrics().record_error()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        get_service_metrics().record_error()
        logger.error("rag_query_llm_error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream LLM error: {exc}",
        ) from exc

    span_ctx = trace.get_current_span().get_span_context()
    trace_id = f"{span_ctx.trace_id:032x}" if span_ctx and span_ctx.is_valid else None

    cost_acc = state.get("cost_accumulator")
    usage = UsageSummary(**cost_acc.to_dict()) if cost_acc else UsageSummary()
    report = state.get("verification_report") or VerificationReport(
        total_claims=0,
        verified_claims=0,
        rejected_claims=0,
        accuracy=0.0,
        all_verified=False,
        claims=[],
    )

    return QueryResponse(
        query=request.query,
        answer=state.get("final_answer", ""),
        refused=bool(state.get("refused", False)),
        refusal_reason=state.get("refusal_reason", ""),
        route=state.get("route", "direct_rag"),
        is_multi_hop=bool(state.get("is_multi_hop", False)),
        sub_queries=state.get("sub_queries", []),
        rewrite_count=int(state.get("rewrite_count", 0)),
        rewritten_queries=state.get("rewritten_queries", []),
        relevance_score=float(state.get("relevance_score", 0.0)),
        confidence=float(state.get("confidence", 0.0)),
        citations=state.get("citations", []),
        verification=report,
        usage=usage,
        retrieval_latency_ms=float(state.get("retrieval_latency_ms", 0.0)),
        total_latency_ms=float(state.get("total_latency_ms", 0.0)),
        trace_id=trace_id,
        trace=state.get("trace_steps", []) if request.include_trace else [],
        retrieved_chunks=state.get("retrieved_chunks", []) if request.include_chunks else None,
    )
