"""FastAPI endpoint tests covering health, ingestion, retrieval, query, errors, and metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.dependencies import AppContainer
from src.api.main import create_app
from tests.conftest import ScriptedFakeLLM

_CHUNK_ID_RE = re.compile(r"chunk_id=([^\s|]+)")


def _make_llm() -> ScriptedFakeLLM:
    def handler(schema, msgs, attempt):
        text = msgs[-1].content
        if schema == "RoutingDecision":
            return json.dumps({"route": "direct_rag", "reasoning": "ok", "sub_queries": []})
        if schema == "GradingDecision":
            m = _CHUNK_ID_RE.search(text)
            cid = m.group(1) if m else "missing"
            return json.dumps(
                {
                    "relevant_chunk_ids": [cid],
                    "relevance_score": 0.9,
                    "is_sufficient": True,
                    "reasoning": "ok",
                }
            )
        if schema == "DraftAnswer":
            m = _CHUNK_ID_RE.search(text)
            cid = m.group(1) if m else "missing"
            newline_idx = text.find("\n", m.end()) if m else -1
            after = text[newline_idx + 1 :] if newline_idx != -1 else ""
            lines = [ln.strip() for ln in after.splitlines() if ln.strip() and not ln.startswith("###")]
            quote = lines[0][:80] if lines else "Qdrant hybrid search"
            return json.dumps(
                {
                    "answer": "Grounded API response.",
                    "claims": [{"statement": "API claim.", "chunk_id": cid, "exact_quote": quote}],
                    "insufficient_evidence": False,
                    "confidence": 0.95,
                }
            )
        raise AssertionError(schema)

    return ScriptedFakeLLM(handler)


def test_full_api_lifecycle(test_settings, memory_store, fake_embedder, fake_reranker) -> None:
    container = AppContainer(
        settings=test_settings,
        store=memory_store,
        embedder=fake_embedder,
        reranker=fake_reranker,
        llm=_make_llm(),
    )
    app = create_app(settings=test_settings, container=container)

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["qdrant_ok"] is True
        assert "X-Request-ID" in h.headers

        # 2. Ingest Markdown and real PDF
        md_bytes = Path("data/documents/qdrant_hybrid_search.md").read_bytes()
        ing_md = client.post(
            "/v1/documents/ingest",
            files={"file": ("qdrant_hybrid_search.md", md_bytes, "text/markdown")},
            data={"tags": "qdrant,retrieval"},
        )
        assert ing_md.status_code == 201
        md_doc_id = ing_md.json()["doc_id"]
        assert ing_md.json()["chunk_count"] >= 1

        pdf_bytes = Path("data/documents/deployment_and_eval_guide.pdf").read_bytes()
        ing_pdf = client.post(
            "/v1/documents/ingest",
            files={"file": ("deployment_and_eval_guide.pdf", pdf_bytes, "application/pdf")},
        )
        assert ing_pdf.status_code == 201
        assert ing_pdf.json()["file_type"] == "pdf"

        # Reject invalid extension
        bad = client.post(
            "/v1/documents/ingest",
            files={"file": ("bad.exe", b"nope", "application/octet-stream")},
        )
        assert bad.status_code == 400

        # 3. List documents
        listed = client.get("/v1/documents")
        assert listed.status_code == 200
        assert listed.json()["total_documents"] == 2

        # 4. Direct hybrid retrieve
        ret = client.post(
            "/v1/retrieve",
            json={"query": "BAAI/bge-small-en-v1.5 384-dimensional", "mode": "hybrid", "top_k": 3},
        )
        assert ret.status_code == 200
        assert ret.json()["reranked"] is True
        assert 1 <= len(ret.json()["chunks"]) <= 3

        # 5. Full Agentic RAG query
        q = client.post(
            "/v1/query",
            json={
                "query": "Which dense embedding model does Qdrant use?",
                "include_chunks": True,
                "include_trace": True,
            },
        )
        assert q.status_code == 200
        body = q.json()
        assert body["refused"] is False
        assert body["verification"]["accuracy"] == 1.0
        assert body["usage"]["llm_calls"] == 3
        assert len(body["trace"]) >= 4
        assert body["retrieved_chunks"] is not None

        # 6. Metrics endpoint reflects query
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["queries"]["total"] >= 1

        # 7. Delete document and verify 404 on repeat
        deleted = client.delete(f"/v1/documents/{md_doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        missing = client.delete(f"/v1/documents/{md_doc_id}")
        assert missing.status_code == 404


def test_query_returns_503_when_llm_key_missing(
    test_settings, memory_store, fake_embedder, fake_reranker
) -> None:
    cfg = test_settings.model_copy(update={"llm_provider": "gemini", "gemini_api_key": None})
    container = AppContainer(
        settings=cfg,
        store=memory_store,
        embedder=fake_embedder,
        reranker=fake_reranker,
        llm=None,
    )
    app = create_app(settings=cfg, container=container)
    with TestClient(app) as client:
        resp = client.post("/v1/query", json={"query": "Test missing key handling"})
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]
