"""API schemas for health, readiness, and service metrics endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    qdrant_ok: bool
    collection: dict[str, Any]
    llm_provider: str
    llm_model: str
    reranker_enabled: bool
    reranker_model: str
