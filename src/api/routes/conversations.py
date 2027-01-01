"""Conversation management routes with persisted multi-turn query history."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from src.api.auth import CurrentUserDep, DbDep
from src.db.models import Conversation, QueryRecord

router = APIRouter(prefix="/v1/conversations", tags=["conversations"])


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=200)
    collection_id: str | None = None


class ConversationUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class ConversationSummary(BaseModel):
    id: str
    title: str
    collection_id: str | None = None
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class QueryHistoryItem(BaseModel):
    id: str
    conversation_id: str | None = None
    query: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    route: str
    is_multi_hop: bool
    sub_queries: list[str]
    rewrite_count: int
    rewritten_queries: list[str]
    relevance_score: float
    confidence: float
    retrieval_mode: str
    use_reranker: bool
    top_k: int
    citations: list[dict[str, Any]]
    verification: dict[str, Any]
    usage: dict[str, Any]
    trace: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    retrieval_latency_ms: float
    total_latency_ms: float
    trace_id: str | None = None
    status: str
    error_message: str | None = None
    human_rating: int | None = None
    human_faithfulness: float | None = None
    human_answer_relevance: float | None = None
    human_notes: str | None = None
    created_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[QueryHistoryItem]


def serialize_query_record(q: QueryRecord) -> QueryHistoryItem:
    return QueryHistoryItem(
        id=q.id,
        conversation_id=q.conversation_id,
        query=q.query_text,
        answer=q.answer_text,
        refused=q.refused,
        refusal_reason=q.refusal_reason,
        route=q.route,
        is_multi_hop=q.is_multi_hop,
        sub_queries=q.sub_queries or [],
        rewrite_count=q.rewrite_count,
        rewritten_queries=q.rewritten_queries or [],
        relevance_score=q.relevance_score,
        confidence=q.confidence,
        retrieval_mode=q.retrieval_mode,
        use_reranker=q.use_reranker,
        top_k=q.top_k,
        citations=q.citations or [],
        verification=q.verification or {},
        usage=q.usage or {},
        trace=q.trace_steps or [],
        retrieved_chunks=q.retrieved_chunks or [],
        retrieval_latency_ms=q.retrieval_latency_ms,
        total_latency_ms=q.total_latency_ms,
        trace_id=q.trace_id,
        status=q.status,
        error_message=q.error_message,
        human_rating=q.human_rating,
        human_faithfulness=q.human_faithfulness,
        human_answer_relevance=q.human_answer_relevance,
        human_notes=q.human_notes,
        created_at=q.created_at,
    )


@router.get("", response_model=list[ConversationSummary])
async def list_conversations(current_user: CurrentUserDep, db: DbDep) -> list[ConversationSummary]:
    """List conversations belonging to the authenticated user."""
    convs = db.scalars(
        select(Conversation)
        .where(Conversation.owner_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
    ).all()
    counts = {
        row[0]: int(row[1] or 0)
        for row in db.execute(
            select(QueryRecord.conversation_id, func.count(QueryRecord.id))
            .where(QueryRecord.owner_id == current_user.id)
            .group_by(QueryRecord.conversation_id)
        ).all()
    }
    return [
        ConversationSummary(
            id=c.id,
            title=c.title,
            collection_id=c.collection_id,
            message_count=counts.get(c.id, 0),
            created_at=c.created_at,
            updated_at=c.updated_at,
        )
        for c in convs
    ]


@router.post("", response_model=ConversationSummary, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    payload: ConversationCreateRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> ConversationSummary:
    conv = Conversation(
        owner_id=current_user.id,
        title=payload.title.strip(),
        collection_id=payload.collection_id,
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return ConversationSummary(
        id=conv.id,
        title=conv.title,
        collection_id=conv.collection_id,
        message_count=0,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> ConversationDetail:
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == current_user.id
        )
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    messages = db.scalars(
        select(QueryRecord)
        .where(
            QueryRecord.conversation_id == conv.id,
            QueryRecord.owner_id == current_user.id,
        )
        .order_by(QueryRecord.created_at.asc())
    ).all()
    return ConversationDetail(
        id=conv.id,
        title=conv.title,
        collection_id=conv.collection_id,
        message_count=len(messages),
        created_at=conv.created_at,
        updated_at=conv.updated_at,
        messages=[serialize_query_record(m) for m in messages],
    )


@router.patch("/{conversation_id}", response_model=ConversationSummary)
async def rename_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    current_user: CurrentUserDep,
    db: DbDep,
) -> ConversationSummary:
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == current_user.id
        )
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    conv.title = payload.title.strip()
    db.commit()
    db.refresh(conv)
    msg_count = db.scalar(
        select(func.count(QueryRecord.id)).where(
            QueryRecord.conversation_id == conv.id,
            QueryRecord.owner_id == current_user.id,
        )
    )
    return ConversationSummary(
        id=conv.id,
        title=conv.title,
        collection_id=conv.collection_id,
        message_count=int(msg_count or 0),
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> dict[str, object]:
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == current_user.id
        )
    )
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    db.delete(conv)
    db.commit()
    return {"id": conversation_id, "deleted": True}
