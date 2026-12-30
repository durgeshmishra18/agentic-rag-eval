"""Health, readiness, and service metrics endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from src.api.dependencies import AppContainer, get_container
from src.api.schemas.health import HealthResponse
from src.observability.metrics import get_service_metrics

router = APIRouter(tags=["observability"])
ContainerDep = Annotated[AppContainer, Depends(get_container)]


@router.get("/health", response_model=HealthResponse)
async def health(container: ContainerDep) -> HealthResponse:
    """Liveness and component health endpoint."""
    qdrant_ok = container.store.health_check()
    stats = container.store.collection_stats() if qdrant_ok else {"exists": False}
    cfg = container.settings
    return HealthResponse(
        status="ok" if qdrant_ok else "degraded",
        service=cfg.app_name,
        version="0.1.0",
        environment=cfg.app_env,
        qdrant_ok=qdrant_ok,
        collection=stats,
        llm_provider=cfg.llm_provider,
        llm_model=cfg.llm_model,
        reranker_enabled=cfg.reranker_enabled,
        reranker_model=cfg.reranker_model,
    )


@router.get("/metrics")
async def metrics() -> dict[str, Any]:
    """Return runtime latency percentiles, claim accuracy, and token/cost totals."""
    return get_service_metrics().snapshot()
