"""SQLAlchemy ORM models for users, collections, documents, queries, and experiments."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _uuid_str() -> str:
    return uuid.uuid4().hex


class User(Base):
    """Registered platform user with isolated documents, chats, and experiments."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="user", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    collections: Mapped[list[Collection]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )
    documents: Mapped[list[DocumentRecord]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )
    conversations: Mapped[list[Conversation]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )
    experiments: Mapped[list[EvaluationExperiment]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )


class Collection(Base):
    """Logical document collection owned by a single user."""

    __tablename__ = "collections"
    __table_args__ = (UniqueConstraint("owner_id", "name", name="uq_collection_owner_name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    owner_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    owner: Mapped[User] = relationship(back_populates="collections")
    documents: Mapped[list[DocumentRecord]] = relationship(back_populates="collection")


class DocumentRecord(Base):
    """Persistent document catalog entry synchronized with Qdrant chunk vectors."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("owner_id", "doc_id", name="uq_document_owner_doc_id"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    doc_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    owner_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    collection_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("collections.id", ondelete="SET NULL"), index=True, nullable=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    chunk_size_tokens: Mapped[int] = mapped_column(Integer, default=450, nullable=False)
    chunk_overlap_tokens: Mapped[int] = mapped_column(Integer, default=80, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="processing", index=True, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    storage_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    owner: Mapped[User] = relationship(back_populates="documents")
    collection: Mapped[Collection | None] = relationship(back_populates="documents")


class Conversation(Base):
    """Multi-turn chat session belonging to a user."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    owner_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    collection_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("collections.id", ondelete="SET NULL"), index=True, nullable=True
    )
    title: Mapped[str] = mapped_column(String(200), default="New Conversation", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    owner: Mapped[User] = relationship(back_populates="conversations")
    queries: Mapped[list[QueryRecord]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="QueryRecord.created_at",
    )


class QueryRecord(Base):
    """Persisted Agentic RAG query, verified answer, execution trace, and optional human eval."""

    __tablename__ = "query_records"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    conversation_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=True
    )
    owner_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    collection_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    answer_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    refused: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    refusal_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    route: Mapped[str] = mapped_column(String(32), default="direct_rag", nullable=False)
    is_multi_hop: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    sub_queries: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    rewrite_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rewritten_queries: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    retrieval_mode: Mapped[str] = mapped_column(String(32), default="hybrid", nullable=False)
    use_reranker: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    verification: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    usage: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    trace_steps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    retrieved_chunks: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    retrieval_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    citation_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    verified_claims: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rejected_claims: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Manual / Human evaluation fields (distinct from automated metrics)
    human_rating: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 1=up, -1=down
    human_faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0.0 - 1.0
    human_answer_relevance: Mapped[float | None] = mapped_column(Float, nullable=True)  # 0.0 - 1.0
    human_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    conversation: Mapped[Conversation | None] = relationship(back_populates="queries")


class EvaluationExperiment(Base):
    """Saved configuration and metadata for a reproducible retrieval ablation experiment."""

    __tablename__ = "evaluation_experiments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    owner_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(120), nullable=False)
    docs_scope: Mapped[str] = mapped_column(String(64), default="builtin", nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    include_reranker: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    queries_evaluated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    owner: Mapped[User] = relationship(back_populates="experiments")
    arms: Mapped[list[ExperimentArmResult]] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
        order_by="ExperimentArmResult.id",
    )


class ExperimentArmResult(Base):
    """Quantitative metrics for a single retrieval configuration arm inside an experiment."""

    __tablename__ = "experiment_arm_results"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid_str)
    experiment_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("evaluation_experiments.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    arm_name: Mapped[str] = mapped_column(String(64), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    use_reranker: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    queries_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    hit_rate_at_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    recall_at_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    precision_at_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mrr_at_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ndcg_at_k: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    p95_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_embed_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_search_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    avg_rerank_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    per_query_results: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)

    experiment: Mapped[EvaluationExperiment] = relationship(back_populates="arms")
