"""RAG ablation experimentation routes running real retrieval benchmarks and persisting results."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from evals.benchmark_ablation import run_ablation_with_retriever
from src.api.auth import CurrentUserDep, DbDep
from src.api.dependencies import AppContainer, get_container
from src.db.models import EvaluationExperiment, ExperimentArmResult
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.qdrant_store import QdrantHybridStore
from src.observability.logging import get_logger
from src.retrieval.hybrid_retriever import HybridRetriever

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/experiments", tags=["experiments"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]

DATASETS_DIR = Path("evals/datasets")
BUILTIN_DOCS_DIR = Path("data/documents")


class RunExperimentRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    dataset_name: str = Field(default="smoke_v1.jsonl")
    top_k: int = Field(default=5, ge=1, le=20)
    include_reranker: bool = Field(default=False)
    capture_per_query: bool = Field(default=True)
    max_queries: int | None = Field(default=None, ge=1, le=200)


class ArmResultResponse(BaseModel):
    arm_name: str
    mode: str
    use_reranker: bool
    queries_count: int
    hit_rate_at_k: float
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_embed_ms: float
    avg_search_ms: float
    avg_rerank_ms: float
    per_query_results: list[dict[str, Any]] = Field(default_factory=list)


class ExperimentResponse(BaseModel):
    id: str
    name: str
    dataset_name: str
    docs_scope: str
    top_k: int
    include_reranker: bool
    queries_evaluated: int
    status: str
    error_message: str | None = None
    config: dict[str, Any]
    created_at: datetime
    completed_at: datetime | None = None
    arms: list[ArmResultResponse]


def _serialize_experiment(exp: EvaluationExperiment, *, include_per_query: bool = True) -> ExperimentResponse:
    return ExperimentResponse(
        id=exp.id,
        name=exp.name,
        dataset_name=exp.dataset_name,
        docs_scope=exp.docs_scope,
        top_k=exp.top_k,
        include_reranker=exp.include_reranker,
        queries_evaluated=exp.queries_evaluated,
        status=exp.status,
        error_message=exp.error_message,
        config=exp.config_json or {},
        created_at=exp.created_at,
        completed_at=exp.completed_at,
        arms=[
            ArmResultResponse(
                arm_name=a.arm_name,
                mode=a.mode,
                use_reranker=a.use_reranker,
                queries_count=a.queries_count,
                hit_rate_at_k=a.hit_rate_at_k,
                recall_at_k=a.recall_at_k,
                precision_at_k=a.precision_at_k,
                mrr_at_k=a.mrr_at_k,
                ndcg_at_k=a.ndcg_at_k,
                avg_latency_ms=a.avg_latency_ms,
                p95_latency_ms=a.p95_latency_ms,
                avg_embed_ms=a.avg_embed_ms,
                avg_search_ms=a.avg_search_ms,
                avg_rerank_ms=a.avg_rerank_ms,
                per_query_results=(a.per_query_results or []) if include_per_query else [],
            )
            for a in exp.arms
        ],
    )


def _list_available_datasets() -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    if not DATASETS_DIR.exists():
        return datasets
    for path in sorted(DATASETS_DIR.glob("*.jsonl")):
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        answerable = sum(1 for r in rows if not r.get("should_refuse", False))
        datasets.append(
            {
                "name": path.name,
                "total_queries": len(rows),
                "answerable_queries": answerable,
                "unanswerable_queries": len(rows) - answerable,
            }
        )
    return datasets


@router.get("/datasets")
async def list_datasets(current_user: CurrentUserDep) -> list[dict[str, Any]]:
    """List available evaluation JSONL datasets."""
    return _list_available_datasets()


@router.get("", response_model=list[ExperimentResponse])
async def list_experiments(
    current_user: CurrentUserDep,
    db: DbDep,
) -> list[ExperimentResponse]:
    """List saved retrieval experiments for the authenticated user."""
    exps = db.scalars(
        select(EvaluationExperiment)
        .where(EvaluationExperiment.owner_id == current_user.id)
        .order_by(EvaluationExperiment.created_at.desc())
    ).all()
    return [_serialize_experiment(e, include_per_query=False) for e in exps]


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(
    experiment_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> ExperimentResponse:
    exp = db.scalar(
        select(EvaluationExperiment).where(
            EvaluationExperiment.id == experiment_id,
            EvaluationExperiment.owner_id == current_user.id,
        )
    )
    if exp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    return _serialize_experiment(exp, include_per_query=True)


@router.delete("/{experiment_id}")
async def delete_experiment(
    experiment_id: str,
    current_user: CurrentUserDep,
    db: DbDep,
) -> dict[str, object]:
    exp = db.scalar(
        select(EvaluationExperiment).where(
            EvaluationExperiment.id == experiment_id,
            EvaluationExperiment.owner_id == current_user.id,
        )
    )
    if exp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    db.delete(exp)
    db.commit()
    return {"id": experiment_id, "deleted": True}


def _execute_builtin_ablation(
    container: AppContainer,
    rows: list[dict[str, Any]],
    dataset_name: str,
    top_k: int,
    include_reranker: bool,
    capture_per_query: bool,
) -> dict[str, Any]:
    """Run standardized ablation on an isolated in-memory Qdrant index over built-in docs."""
    cfg = container.settings.model_copy(
        update={
            "qdrant_mode": "memory",
            "qdrant_collection_name": "eval_benchmark_docs",
        }
    )
    eval_store = QdrantHybridStore.from_settings(cfg)
    embedder = container.get_embedder()
    DocumentIngestionService(store=eval_store, embedder=embedder, settings=cfg).ingest_directory(
        BUILTIN_DOCS_DIR
    )
    retriever = HybridRetriever(
        store=eval_store,
        embedder=embedder,
        reranker=container.reranker,
        settings=cfg,
    )
    return run_ablation_with_retriever(
        retriever,
        rows,
        dataset_name=dataset_name,
        top_k=top_k,
        include_reranker=include_reranker,
        capture_per_query=capture_per_query,
    )


@router.post("/run", response_model=ExperimentResponse, status_code=status.HTTP_201_CREATED)
async def run_experiment(
    payload: RunExperimentRequest,
    current_user: CurrentUserDep,
    container: ContainerDep,
    db: DbDep,
) -> ExperimentResponse:
    """Execute a reproducible multi-arm retrieval ablation benchmark and save results."""
    # Safe dataset path resolution preventing directory traversal
    safe_name = Path(payload.dataset_name).name
    dataset_path = (DATASETS_DIR / safe_name).resolve()
    if not dataset_path.exists() or dataset_path.parent != DATASETS_DIR.resolve():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Evaluation dataset {payload.dataset_name!r} not found.",
        )
    if not BUILTIN_DOCS_DIR.exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Built-in benchmark corpus (data/documents) is missing on the server.",
        )

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if payload.max_queries:
        answerable = [r for r in rows if not r.get("should_refuse", False)][: payload.max_queries]
        rows = answerable

    exp = EvaluationExperiment(
        owner_id=current_user.id,
        name=payload.name.strip(),
        dataset_name=safe_name,
        docs_scope="builtin",
        top_k=payload.top_k,
        include_reranker=payload.include_reranker,
        status="running",
        config_json={
            "dense_model": container.settings.dense_embedding_model,
            "sparse_model": container.settings.sparse_embedding_model,
            "reranker_model": container.settings.reranker_model if payload.include_reranker else None,
            "prefetch_limit": container.settings.prefetch_limit,
            "rrf_top_k": container.settings.rrf_top_k,
            "chunk_size_tokens": container.settings.chunk_size_tokens,
            "chunk_overlap_tokens": container.settings.chunk_overlap_tokens,
            "corpus": "data/documents",
        },
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    try:
        report = await asyncio.to_thread(
            _execute_builtin_ablation,
            container,
            rows,
            safe_name,
            payload.top_k,
            payload.include_reranker,
            payload.capture_per_query,
        )
        k = payload.top_k
        for arm in report["arms"]:
            db.add(
                ExperimentArmResult(
                    experiment_id=exp.id,
                    arm_name=arm["arm"],
                    mode=arm["mode"],
                    use_reranker=bool(arm["reranker"]),
                    queries_count=int(arm["queries"]),
                    hit_rate_at_k=float(arm[f"hit_rate@{k}"]),
                    recall_at_k=float(arm[f"recall@{k}"]),
                    precision_at_k=float(arm[f"precision@{k}"]),
                    mrr_at_k=float(arm[f"mrr@{k}"]),
                    ndcg_at_k=float(arm[f"ndcg@{k}"]),
                    avg_latency_ms=float(arm["avg_latency_ms"]),
                    p95_latency_ms=float(arm["p95_latency_ms"]),
                    avg_embed_ms=float(arm.get("avg_embed_ms", 0.0)),
                    avg_search_ms=float(arm.get("avg_search_ms", 0.0)),
                    avg_rerank_ms=float(arm.get("avg_rerank_ms", 0.0)),
                    per_query_results=arm.get("per_query", []),
                )
            )
        exp.queries_evaluated = int(report["queries_evaluated"])
        exp.status = "completed"
        exp.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(exp)
    except Exception as exc:
        logger.exception("experiment_failed", extra={"experiment_id": exp.id, "error": str(exc)})
        exp.status = "failed"
        exp.error_message = str(exc)
        exp.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(exp)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Experiment execution failed: {exc}",
        ) from exc

    return _serialize_experiment(exp, include_per_query=True)
