"""Retrieval, self-correcting Agentic RAG query, SSE streaming, history, and feedback routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from sqlalchemy import select

from src.agent.state import VerificationReport
from src.api.auth import CurrentUserDep, DbDep
from src.api.dependencies import AppContainer, get_container
from src.api.rate_limit import client_rate_key, rate_limiter
from src.api.routes.conversations import QueryHistoryItem, serialize_query_record
from src.api.schemas.query import (
    QueryFeedbackRequest,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    UsageSummary,
)
from src.db.models import Conversation, QueryRecord
from src.llm.base import LLMConfigurationError, LLMError
from src.observability.logging import get_logger
from src.observability.metrics import get_service_metrics
from src.retrieval.models import RetrievalFilter

logger = get_logger(__name__)
router = APIRouter(prefix="/v1", tags=["rag"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


def _scoped_filter(
    base_filter: RetrievalFilter | None,
    *,
    owner_id: str,
    collection_id: str | None,
) -> RetrievalFilter:
    """Always enforce owner_id (and optional collection_id) on Qdrant retrieval."""
    if base_filter is None:
        return RetrievalFilter(owner_id=owner_id, collection_id=collection_id)
    return base_filter.model_copy(
        update={
            "owner_id": owner_id,
            "collection_id": collection_id or base_filter.collection_id,
        }
    )


def _resolve_conversation(
    db,
    *,
    owner_id: str,
    conversation_id: str | None,
    collection_id: str | None,
    query_text: str,
) -> Conversation:
    if conversation_id:
        conv = db.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_id == owner_id,
            )
        )
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
        conv.updated_at = datetime.now(UTC)
        return conv

    title = query_text.strip()[:72] + ("..." if len(query_text.strip()) > 72 else "")
    conv = Conversation(
        owner_id=owner_id,
        collection_id=collection_id,
        title=title or "New Conversation",
    )
    db.add(conv)
    db.flush()
    return conv


def _build_query_response_and_record(
    *,
    db,
    owner_id: str,
    conv: Conversation,
    request: QueryRequest,
    state: dict,
    trace_id: str | None,
) -> QueryResponse:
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
    trace_steps = state.get("trace_steps", [])
    chunks = state.get("retrieved_chunks", [])
    citations = state.get("citations", [])

    rec = QueryRecord(
        conversation_id=conv.id,
        owner_id=owner_id,
        collection_id=request.collection_id or conv.collection_id,
        query_text=request.query,
        answer_text=state.get("final_answer", ""),
        refused=bool(state.get("refused", False)),
        refusal_reason=state.get("refusal_reason", ""),
        route=state.get("route", "direct_rag"),
        is_multi_hop=bool(state.get("is_multi_hop", False)),
        sub_queries=list(state.get("sub_queries", [])),
        rewrite_count=int(state.get("rewrite_count", 0)),
        rewritten_queries=list(state.get("rewritten_queries", [])),
        relevance_score=float(state.get("relevance_score", 0.0)),
        confidence=float(state.get("confidence", 0.0)),
        retrieval_mode=request.mode,
        use_reranker=bool(request.use_reranker) if request.use_reranker is not None else False,
        top_k=request.top_k,
        citations=[c.model_dump() if hasattr(c, "model_dump") else c for c in citations],
        verification=report.model_dump(),
        usage=usage.model_dump(),
        trace_steps=[s.model_dump() if hasattr(s, "model_dump") else s for s in trace_steps],
        retrieved_chunks=[c.model_dump() if hasattr(c, "model_dump") else c for c in chunks],
        retrieval_latency_ms=float(state.get("retrieval_latency_ms", 0.0)),
        total_latency_ms=float(state.get("total_latency_ms", 0.0)),
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        estimated_cost_usd=usage.estimated_cost_usd,
        citation_accuracy=report.accuracy,
        verified_claims=report.verified_claims,
        rejected_claims=report.rejected_claims,
        trace_id=trace_id,
        status="completed",
    )
    conv.updated_at = datetime.now(UTC)
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return QueryResponse(
        id=rec.id,
        conversation_id=conv.id,
        query=request.query,
        answer=rec.answer_text,
        refused=rec.refused,
        refusal_reason=rec.refusal_reason,
        route=rec.route,
        is_multi_hop=rec.is_multi_hop,
        sub_queries=rec.sub_queries,
        rewrite_count=rec.rewrite_count,
        rewritten_queries=rec.rewritten_queries,
        relevance_score=rec.relevance_score,
        confidence=rec.confidence,
        citations=citations,
        verification=report,
        usage=usage,
        retrieval_latency_ms=rec.retrieval_latency_ms,
        total_latency_ms=rec.total_latency_ms,
        trace_id=trace_id,
        trace=trace_steps if request.include_trace else [],
        retrieved_chunks=chunks if request.include_chunks else None,
    )


def _record_failed_query(db, owner_id: str, conv: Conversation, request: QueryRequest, error: str) -> None:
    rec = QueryRecord(
        conversation_id=conv.id,
        owner_id=owner_id,
        collection_id=request.collection_id or conv.collection_id,
        query_text=request.query,
        answer_text="",
        refused=False,
        route="direct_rag",
        retrieval_mode=request.mode,
        use_reranker=bool(request.use_reranker) if request.use_reranker is not None else False,
        top_k=request.top_k,
        status="failed",
        error_message=error[:1000],
    )
    db.add(rec)
    db.commit()


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(
    request: RetrieveRequest,
    current_user: CurrentUserDep,
    container: ContainerDep,
) -> RetrieveResponse:
    """Direct user-isolated hybrid (dense + BM25 + RRF) / dense / sparse retrieval endpoint."""
    scoped = _scoped_filter(
        request.filters,
        owner_id=current_user.id,
        collection_id=request.collection_id,
    )
    result = await container.get_retriever().retrieve(
        request.query,
        mode=request.mode,
        prefetch_limit=request.prefetch_limit,
        top_k=request.top_k,
        use_reranker=request.use_reranker,
        retrieval_filter=scoped,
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
    http_request: Request,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
) -> QueryResponse:
    """Execute the full LangGraph Agentic RAG pipeline with deterministic citation verification."""
    if container.settings.rate_limit_enabled:
        rate_limiter.check(
            client_rate_key(http_request, "query", current_user.id),
            limit=container.settings.rate_limit_query_per_minute,
        )

    conv = _resolve_conversation(
        db,
        owner_id=current_user.id,
        conversation_id=request.conversation_id,
        collection_id=request.collection_id,
        query_text=request.query,
    )
    scoped = _scoped_filter(
        request.filters,
        owner_id=current_user.id,
        collection_id=request.collection_id or conv.collection_id,
    )

    try:
        runner = container.get_agent_runner()
        state = await runner.run(
            request.query,
            retrieval_filter=scoped,
            retrieval_mode=request.mode,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            max_retries=request.max_retries,
        )
    except LLMConfigurationError as exc:
        get_service_metrics().record_error()
        _record_failed_query(db, current_user.id, conv, request, str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        get_service_metrics().record_error()
        _record_failed_query(db, current_user.id, conv, request, str(exc))
        logger.error("rag_query_llm_error", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream LLM error: {exc}",
        ) from exc

    span_ctx = trace.get_current_span().get_span_context()
    trace_id = f"{span_ctx.trace_id:032x}" if span_ctx and span_ctx.is_valid else None

    return _build_query_response_and_record(
        db=db,
        owner_id=current_user.id,
        conv=conv,
        request=request,
        state=state,
        trace_id=trace_id,
    )


@router.post("/query/stream")
async def query_rag_stream(
    request: QueryRequest,
    http_request: Request,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
) -> StreamingResponse:
    """Stream real-time LangGraph node execution updates as Server-Sent Events (SSE)."""
    if container.settings.rate_limit_enabled:
        rate_limiter.check(
            client_rate_key(http_request, "query", current_user.id),
            limit=container.settings.rate_limit_query_per_minute,
        )

    conv = _resolve_conversation(
        db,
        owner_id=current_user.id,
        conversation_id=request.conversation_id,
        collection_id=request.collection_id,
        query_text=request.query,
    )
    db.commit()
    scoped = _scoped_filter(
        request.filters,
        owner_id=current_user.id,
        collection_id=request.collection_id or conv.collection_id,
    )

    async def event_generator():
        yield f"data: {json.dumps({'type': 'meta', 'conversation_id': conv.id})}\n\n"
        try:
            runner = container.get_agent_runner()
            span_ctx = trace.get_current_span().get_span_context()
            trace_id = f"{span_ctx.trace_id:032x}" if span_ctx and span_ctx.is_valid else None

            async for item in runner.run_stream(
                request.query,
                retrieval_filter=scoped,
                retrieval_mode=request.mode,
                use_reranker=request.use_reranker,
                top_k=request.top_k,
                max_retries=request.max_retries,
            ):
                if item["event"] == "node_complete":
                    payload = {
                        "type": "node",
                        "node": item["node"],
                        "step": item["step"],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                elif item["event"] == "final":
                    resp = _build_query_response_and_record(
                        db=db,
                        owner_id=current_user.id,
                        conv=conv,
                        request=request,
                        state=item["state"],
                        trace_id=trace_id,
                    )
                    yield f"data: {json.dumps({'type': 'final', 'response': resp.model_dump()})}\n\n"
        except LLMConfigurationError as exc:
            get_service_metrics().record_error()
            _record_failed_query(db, current_user.id, conv, request, str(exc))
            yield f"data: {json.dumps({'type': 'error', 'status': 503, 'detail': str(exc)})}\n\n"
        except LLMError as exc:
            get_service_metrics().record_error()
            _record_failed_query(db, current_user.id, conv, request, str(exc))
            yield f"data: {json.dumps({'type': 'error', 'status': 502, 'detail': f'Upstream LLM error: {exc}'})}\n\n"
        except Exception as exc:
            get_service_metrics().record_error()
            _record_failed_query(db, current_user.id, conv, request, str(exc))
            yield f"data: {json.dumps({'type': 'error', 'status': 500, 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/queries", response_model=list[QueryHistoryItem])
async def list_queries(
    current_user: CurrentUserDep,
    db: DbDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[QueryHistoryItem]:
    """List recent executed Agentic RAG queries and traces for the authenticated user."""
    records = db.scalars(
        select(QueryRecord)
        .where(QueryRecord.owner_id == current_user.id)
        .order_by(QueryRecord.created_at.desc())
        .limit(limit)
    ).all()
    return [serialize_query_record(r) for r in records]


@router.get("/queries/{query_id}", response_model=QueryHistoryItem)
async def get_query_detail(
    query_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> QueryHistoryItem:
    rec = db.scalar(
        select(QueryRecord).where(
            QueryRecord.id == query_id, QueryRecord.owner_id == current_user.id
        )
    )
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query record not found.")
    return serialize_query_record(rec)


@router.post("/queries/{query_id}/feedback", response_model=QueryHistoryItem)
async def submit_query_feedback(
    query_id: str,
    payload: QueryFeedbackRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> QueryHistoryItem:
    """Save manual/human evaluation ratings distinctly from automated verification metrics."""
    rec = db.scalar(
        select(QueryRecord).where(
            QueryRecord.id == query_id, QueryRecord.owner_id == current_user.id
        )
    )
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query record not found.")
    if payload.human_rating is not None:
        rec.human_rating = payload.human_rating if payload.human_rating != 0 else None
    if payload.human_faithfulness is not None:
        rec.human_faithfulness = payload.human_faithfulness
    if payload.human_answer_relevance is not None:
        rec.human_answer_relevance = payload.human_answer_relevance
    if payload.human_notes is not None:
        rec.human_notes = payload.human_notes.strip() or None
    db.commit()
    db.refresh(rec)
    return serialize_query_record(rec)
