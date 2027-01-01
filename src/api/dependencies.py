"""FastAPI dependency container managing shared runtime components."""

from __future__ import annotations

from dataclasses import dataclass, field

from fastapi import Request

from src.agent.graph import AgenticRAGRunner
from src.agent.nodes import AgentDependencies
from src.config import Settings, get_settings
from src.db.database import DatabaseManager
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.embeddings import EmbeddingProvider, get_embedding_provider
from src.ingestion.qdrant_store import QdrantHybridStore
from src.llm.base import BaseLLMClient
from src.llm.factory import create_llm_client
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


@dataclass
class AppContainer:
    """Holds shared service instances attached to FastAPI `app.state`."""

    settings: Settings
    store: QdrantHybridStore
    db: DatabaseManager | None = None
    embedder: EmbeddingProvider | None = None
    reranker: CrossEncoderReranker | None = None
    llm: BaseLLMClient | None = None
    _ingestion_service: DocumentIngestionService | None = field(default=None, init=False)
    _retriever: HybridRetriever | None = field(default=None, init=False)
    _agent_runner: AgenticRAGRunner | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.db is None:
            self.db = DatabaseManager(self.settings.database_url)
        self.db.create_tables()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> AppContainer:
        cfg = settings or get_settings()
        db = DatabaseManager(cfg.database_url)
        db.create_tables()
        return cls(
            settings=cfg,
            store=QdrantHybridStore.from_settings(cfg),
            db=db,
        )

    def get_embedder(self) -> EmbeddingProvider:
        if self.embedder is None:
            self.embedder = get_embedding_provider(self.settings)
        return self.embedder

    def get_ingestion_service(self) -> DocumentIngestionService:
        if self._ingestion_service is None:
            self._ingestion_service = DocumentIngestionService(
                store=self.store,
                embedder=self.get_embedder(),
                settings=self.settings,
            )
        return self._ingestion_service

    def get_retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(
                store=self.store,
                embedder=self.get_embedder(),
                reranker=self.reranker,
                settings=self.settings,
            )
        return self._retriever

    def get_llm(self) -> BaseLLMClient:
        if self.llm is None:
            self.llm = create_llm_client(self.settings)
        return self.llm

    def get_agent_runner(self) -> AgenticRAGRunner:
        if self._agent_runner is None:
            deps = AgentDependencies(
                retriever=self.get_retriever(),
                llm=self.get_llm(),
                settings=self.settings,
            )
            self._agent_runner = AgenticRAGRunner(deps)
        return self._agent_runner

    async def aclose(self) -> None:
        if self.llm is not None:
            await self.llm.aclose()
        if self.db is not None:
            self.db.dispose()


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the AppContainer stored on `app.state`."""
    return request.app.state.container
