"""Comprehensive FastAPI tests: auth, isolation, collections, docs, streaming, analytics, experiments."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

from docx import Document as DocxDocument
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


def _register_and_headers(client: TestClient, email: str, name: str = "Test User") -> dict[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "full_name": name, "password": "StrongPassword123!"},
    )
    assert resp.status_code == 201, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _make_docx_bytes(heading: str, body: str) -> bytes:
    doc = DocxDocument()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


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
        # 1. Public health check & system config (no secrets exposed)
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["qdrant_ok"] is True
        assert "X-Request-ID" in h.headers

        syscfg = client.get("/v1/system/config")
        assert syscfg.status_code == 200
        assert "jwt_secret_key" not in syscfg.json()
        assert "gemini_api_key" not in syscfg.json()

        # 2. Protected routes require JWT
        assert client.get("/v1/documents").status_code == 401
        assert client.post("/v1/query", json={"query": "hello world"}).status_code == 401

        # 3. Register User A and login check
        headers_a = _register_and_headers(client, "alice@example.com", "Alice Engineer")
        dup = client.post(
            "/v1/auth/register",
            json={"email": "alice@example.com", "full_name": "Alice", "password": "StrongPassword123!"},
        )
        assert dup.status_code == 409

        login_ok = client.post(
            "/v1/auth/login",
            json={"email": "alice@example.com", "password": "StrongPassword123!"},
        )
        assert login_ok.status_code == 200
        assert client.get("/v1/auth/me", headers=headers_a).json()["email"] == "alice@example.com"

        bad_login = client.post(
            "/v1/auth/login",
            json={"email": "alice@example.com", "password": "wrong"},
        )
        assert bad_login.status_code == 401

        # 4. Collection creation
        col_resp = client.post(
            "/v1/collections",
            json={"name": "RAG Research", "description": "Core papers and specs"},
            headers=headers_a,
        )
        assert col_resp.status_code == 201
        col_id = col_resp.json()["id"]

        # 5. Ingest Markdown, PDF, TXT, and DOCX
        md_bytes = Path("data/documents/qdrant_hybrid_search.md").read_bytes()
        ing_md = client.post(
            "/v1/documents/ingest",
            files={"file": ("qdrant_hybrid_search.md", md_bytes, "text/markdown")},
            data={"tags": "qdrant,retrieval", "collection_id": col_id, "chunk_size_tokens": "350", "chunk_overlap_tokens": "60"},
            headers=headers_a,
        )
        assert ing_md.status_code == 201, ing_md.text
        md_doc_id = ing_md.json()["doc_id"]
        assert ing_md.json()["chunk_count"] >= 1

        # Duplicate content warning with a different filename
        ing_dup = client.post(
            "/v1/documents/ingest",
            files={"file": ("copy_qdrant.md", md_bytes, "text/markdown")},
            headers=headers_a,
        )
        assert ing_dup.status_code == 201
        assert ing_dup.json()["duplicate_content"] is True

        pdf_bytes = Path("data/documents/deployment_and_eval_guide.pdf").read_bytes()
        ing_pdf = client.post(
            "/v1/documents/ingest",
            files={"file": ("deployment_and_eval_guide.pdf", pdf_bytes, "application/pdf")},
            headers=headers_a,
        )
        assert ing_pdf.status_code == 201
        assert ing_pdf.json()["file_type"] == "pdf"

        txt_bytes = b"FastAPI and LangGraph power self-correcting agentic retrieval pipelines with strict verification."
        ing_txt = client.post(
            "/v1/documents/ingest",
            files={"file": ("notes.txt", txt_bytes, "text/plain")},
            headers=headers_a,
        )
        assert ing_txt.status_code == 201
        assert ing_txt.json()["file_type"] == "txt"

        docx_bytes = _make_docx_bytes(
            "Architecture Overview",
            "This DOCX technical specification verifies parsing of headings and body paragraphs in the ingestion service.",
        )
        ing_docx = client.post(
            "/v1/documents/ingest",
            files={
                "file": (
                    "spec.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            headers=headers_a,
        )
        assert ing_docx.status_code == 201
        assert ing_docx.json()["file_type"] == "docx"

        # Reject invalid extension & spoofed PDF header
        bad_ext = client.post(
            "/v1/documents/ingest",
            files={"file": ("bad.exe", b"nope", "application/octet-stream")},
            headers=headers_a,
        )
        assert bad_ext.status_code == 400

        bad_pdf = client.post(
            "/v1/documents/ingest",
            files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
            headers=headers_a,
        )
        assert bad_pdf.status_code == 400

        # 6. List documents (5 indexed + 1 failed fake.pdf tracked for error inspection), inspect chunks, reprocess
        listed = client.get("/v1/documents", headers=headers_a)
        assert listed.status_code == 200
        assert listed.json()["total_documents"] == 6
        assert any(d["filename"] == "fake.pdf" and d["status"] == "failed" for d in listed.json()["documents"])

        chunks_resp = client.get(f"/v1/documents/{md_doc_id}/chunks", headers=headers_a)
        assert chunks_resp.status_code == 200
        assert chunks_resp.json()["total_chunks"] >= 1

        reproc = client.post(
            f"/v1/documents/{md_doc_id}/reprocess",
            data={"chunk_size_tokens": "400", "chunk_overlap_tokens": "50"},
            headers=headers_a,
        )
        assert reproc.status_code == 200
        assert reproc.json()["replaced_existing"] is True

        # 7. Direct hybrid retrieve
        ret = client.post(
            "/v1/retrieve",
            json={"query": "BAAI/bge-small-en-v1.5 384-dimensional", "mode": "hybrid", "top_k": 3},
            headers=headers_a,
        )
        assert ret.status_code == 200
        assert ret.json()["reranked"] is True
        assert 1 <= len(ret.json()["chunks"]) <= 3

        # 8. Full Agentic RAG query + feedback + SSE stream
        q = client.post(
            "/v1/query",
            json={
                "query": "Which dense embedding model does Qdrant use?",
                "include_chunks": True,
                "include_trace": True,
            },
            headers=headers_a,
        )
        assert q.status_code == 200, q.text
        body = q.json()
        query_id = body["id"]
        conv_id = body["conversation_id"]
        assert body["refused"] is False
        assert body["verification"]["accuracy"] == 1.0
        assert body["usage"]["llm_calls"] == 3
        assert len(body["trace"]) >= 4
        assert body["retrieved_chunks"] is not None

        # Manual feedback clearly separated from automated metrics
        fb = client.post(
            f"/v1/queries/{query_id}/feedback",
            json={"human_rating": 1, "human_faithfulness": 0.95, "human_notes": "Accurate citation"},
            headers=headers_a,
        )
        assert fb.status_code == 200
        assert fb.json()["human_rating"] == 1

        # SSE streaming emits genuine node events and final payload
        with client.stream(
            "POST",
            "/v1/query/stream",
            json={"query": "Explain Qdrant sparse BM25", "conversation_id": conv_id},
            headers=headers_a,
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw_lines = [ln for ln in stream_resp.iter_lines() if ln.startswith("data: ")]
            events = [json.loads(ln.removeprefix("data: ")) for ln in raw_lines]
            assert any(e["type"] == "node" and e["node"] == "route" for e in events)
            assert any(e["type"] == "final" for e in events)

        # 9. Cross-user data isolation check (User B cannot access Alice's docs/chats/queries)
        headers_b = _register_and_headers(client, "bob@example.com", "Bob Engineer")
        assert client.get("/v1/documents", headers=headers_b).json()["total_documents"] == 0
        assert client.get(f"/v1/documents/{md_doc_id}/chunks", headers=headers_b).status_code == 404
        assert client.delete(f"/v1/documents/{md_doc_id}", headers=headers_b).status_code == 404
        assert client.get(f"/v1/conversations/{conv_id}", headers=headers_b).status_code == 404
        assert client.get(f"/v1/queries/{query_id}", headers=headers_b).status_code == 404
        bob_ret = client.post(
            "/v1/retrieve",
            json={"query": "BAAI/bge-small-en-v1.5 384-dimensional", "mode": "hybrid", "top_k": 5},
            headers=headers_b,
        )
        assert bob_ret.status_code == 200
        assert bob_ret.json()["chunks"] == []

        # 10. Analytics overview reflects Alice's automated & manual metrics
        analytics = client.get("/v1/analytics/overview", headers=headers_a)
        assert analytics.status_code == 200
        ov = analytics.json()
        assert ov["kpis"]["total_documents"] == 6
        assert ov["kpis"]["indexed_documents"] == 5
        assert ov["kpis"]["failed_documents"] == 1
        assert ov["kpis"]["completed_queries"] == 2
        assert ov["manual_metrics"]["thumbs_up"] == 1

        # 11. Run ablation experiment using real deterministic retriever pipeline
        datasets = client.get("/v1/experiments/datasets", headers=headers_a)
        assert datasets.status_code == 200
        assert any(d["name"] == "smoke_v1.jsonl" for d in datasets.json())

        exp_resp = client.post(
            "/v1/experiments/run",
            json={
                "name": "Baseline Smoke Ablation",
                "dataset_name": "smoke_v1.jsonl",
                "top_k": 5,
                "include_reranker": False,
                "max_queries": 6,
            },
            headers=headers_a,
        )
        assert exp_resp.status_code == 201, exp_resp.text
        exp_data = exp_resp.json()
        assert len(exp_data["arms"]) == 3
        assert {a["arm_name"] for a in exp_data["arms"]} == {
            "dense_only",
            "sparse_only",
            "hybrid_rrf",
        }

        # Bob cannot see Alice's experiment
        assert client.get(f"/v1/experiments/{exp_data['id']}", headers=headers_b).status_code == 404

        # 12. Metrics endpoint reflects queries
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["queries"]["total"] >= 2

        # 13. Delete document and verify 404 on repeat
        deleted = client.delete(f"/v1/documents/{md_doc_id}", headers=headers_a)
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        missing = client.delete(f"/v1/documents/{md_doc_id}", headers=headers_a)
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
        headers = _register_and_headers(client, "nokey@example.com")
        resp = client.post("/v1/query", json={"query": "Test missing key handling"}, headers=headers)
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]
