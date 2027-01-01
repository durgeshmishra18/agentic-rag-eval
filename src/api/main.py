"""FastAPI application entrypoint for the Evaluated Agentic RAG Service."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.dependencies import AppContainer
from src.api.routes import (
    analytics,
    auth,
    collections,
    conversations,
    documents,
    experiments,
    health,
    query,
)
from src.config import Settings, get_settings
from src.observability.logging import configure_logging, get_logger, request_id_var
from src.observability.tracing import configure_tracing

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or (container.settings if container else get_settings())
    configure_logging(level=cfg.log_level, json_logs=cfg.log_json)
    configure_tracing(cfg)

    runtime_container = container or AppContainer.from_settings(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = runtime_container
        logger.info(
            "service_starting",
            extra={
                "service": cfg.app_name,
                "env": cfg.app_env,
                "qdrant_mode": cfg.qdrant_mode,
                "llm_provider": cfg.llm_provider,
                "llm_model": cfg.llm_model,
            },
        )
        try:
            yield
        finally:
            await runtime_container.aclose()
            logger.info("service_stopped")

    app = FastAPI(
        title="Evaluated Agentic RAG Platform",
        description=(
            "Full-stack, self-correcting LangGraph RAG platform with user authentication, "
            "SQLite/PostgreSQL persistence, hybrid Qdrant retrieval (dense + BM25 + RRF), "
            "Cross-Encoder reranking, deterministic claim-level citation verification, "
            "ablation experimentation, and OpenTelemetry observability."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.container = runtime_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": round(elapsed_ms, 2),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "unhandled_exception",
            extra={"path": request.url.path, "error": str(exc)},
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(collections.router)
    app.include_router(documents.router)
    app.include_router(conversations.router)
    app.include_router(query.router)
    app.include_router(analytics.router)
    app.include_router(experiments.router)

    if cfg.otel_enabled and cfg.app_env != "test":
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app)
        except Exception as exc:  # pragma: no cover
            logger.debug("fastapi_otel_instrumentation_skipped", extra={"error": str(exc)})

    return app


app = create_app()
