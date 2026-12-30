"""Unit tests for the explicit LangGraph StateGraph Agentic RAG workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.agent.graph import AgenticRAGRunner
from src.agent.nodes import AgentDependencies
from src.ingestion.document_service import DocumentIngestionService
from src.retrieval.hybrid_retriever import HybridRetriever
from tests.conftest import ScriptedFakeLLM

_CHUNK_ID_RE = re.compile(r"chunk_id=([^\s|]+)")


def _extract_first_chunk(text: str) -> tuple[str, str]:
    match = _CHUNK_ID_RE.search(text)
    assert match, "Expected chunk_id in prompt"
    cid = match.group(1)
    # Skip past the entire chunk header line to grab the actual chunk body text
    newline_idx = text.find("\n", match.end())
    after = text[newline_idx + 1 :] if newline_idx != -1 else text[match.end() :]
    lines = [ln.strip() for ln in after.splitlines() if ln.strip() and not ln.startswith("###")]
    quote = lines[0][:80] if lines else "Qdrant hybrid search"
    return cid, quote


@pytest.fixture
def populated_retriever(memory_store, fake_embedder, fake_reranker, test_settings) -> HybridRetriever:
    DocumentIngestionService(
        store=memory_store,
        embedder=fake_embedder,
        settings=test_settings,
    ).ingest_directory(Path("data/documents"))
    return HybridRetriever(
        store=memory_store,
        embedder=fake_embedder,
        reranker=fake_reranker,
        settings=test_settings,
    )


@pytest.mark.asyncio
async def test_direct_rag_happy_path_verified_citations(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        user_msg = msgs[-1].content
        if schema == "RoutingDecision":
            return json.dumps(
                {"route": "direct_rag", "reasoning": "Focused doc query", "sub_queries": []}
            )
        if schema == "GradingDecision":
            cid, _ = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "relevant_chunk_ids": [cid],
                    "relevance_score": 0.92,
                    "is_sufficient": True,
                    "reasoning": "Directly answers question.",
                }
            )
        if schema == "DraftAnswer":
            cid, quote = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "answer": "Verified technical explanation grounded in the chunk.",
                    "claims": [
                        {
                            "statement": "Grounded fact from retrieved chunk.",
                            "chunk_id": cid,
                            "exact_quote": quote,
                        }
                    ],
                    "insufficient_evidence": False,
                    "confidence": 0.93,
                }
            )
        raise AssertionError(f"Unexpected schema {schema}")

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("Which dense embedding model does Qdrant use?")
    assert state["refused"] is False
    assert state["route"] == "direct_rag"
    assert state["rewrite_count"] == 0
    assert state["verification_report"].verified_claims == 1
    assert state["verification_report"].accuracy == 1.0
    assert state["cost_accumulator"].llm_calls == 3


@pytest.mark.asyncio
async def test_out_of_scope_bypasses_retrieval_and_refuses(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        assert schema == "RoutingDecision"
        return json.dumps(
            {
                "route": "out_of_scope",
                "reasoning": "Weather query is unrelated to technical docs.",
                "sub_queries": [],
            }
        )

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("What is the weather in Tokyo tomorrow?")
    assert state["refused"] is True
    assert state["route"] == "out_of_scope"
    assert state["retrieval_latency_ms"] == 0.0
    assert state["cost_accumulator"].llm_calls == 1


@pytest.mark.asyncio
async def test_multi_hop_parallel_retrieval_and_dedupe(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        user_msg = msgs[-1].content
        if schema == "RoutingDecision":
            return json.dumps(
                {
                    "route": "multi_hop",
                    "reasoning": "Needs Qdrant and verification specs.",
                    "sub_queries": [
                        "Qdrant Prefetch RRF limit 25",
                        "Deterministic citation exact_substring 1.0",
                    ],
                }
            )
        if schema == "GradingDecision":
            cid, _ = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "relevant_chunk_ids": [cid],
                    "relevance_score": 0.88,
                    "is_sufficient": True,
                    "reasoning": "Both topics covered.",
                }
            )
        if schema == "DraftAnswer":
            cid, quote = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "answer": "Combined answer across both specs.",
                    "claims": [
                        {"statement": "Supported claim.", "chunk_id": cid, "exact_quote": quote}
                    ],
                    "insufficient_evidence": False,
                    "confidence": 0.87,
                }
            )
        raise AssertionError(f"Unexpected schema {schema}")

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("Compare Qdrant RRF prefetch with Tier 1 citation verification.")
    assert state["is_multi_hop"] is True
    assert len(state["sub_queries"]) == 2
    assert state["refused"] is False
    # Deduplicated chunk IDs must be unique
    cids = [c.chunk_id for c in state["retrieved_chunks"]]
    assert len(cids) == len(set(cids))


@pytest.mark.asyncio
async def test_crag_rewrite_recovers_on_second_attempt(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        user_msg = msgs[-1].content
        if schema == "RoutingDecision":
            return json.dumps({"route": "direct_rag", "reasoning": "ok", "sub_queries": []})
        if schema == "GradingDecision":
            if attempt == 0:
                return json.dumps(
                    {
                        "relevant_chunk_ids": [],
                        "relevance_score": 0.2,
                        "is_sufficient": False,
                        "reasoning": "Query too vague.",
                    }
                )
            cid, _ = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "relevant_chunk_ids": [cid],
                    "relevance_score": 0.85,
                    "is_sufficient": True,
                    "reasoning": "Rewrite retrieved relevant chunk.",
                }
            )
        if schema == "RewriteDecision":
            return json.dumps(
                {
                    "rewritten_query": "Qdrant/bm25 models.Modifier.IDF sparse vector",
                    "keywords": ["bm25", "IDF"],
                    "reasoning": "Added exact identifiers.",
                }
            )
        if schema == "DraftAnswer":
            cid, quote = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "answer": "Recovered after rewrite.",
                    "claims": [
                        {"statement": "Claim.", "chunk_id": cid, "exact_quote": quote}
                    ],
                    "insufficient_evidence": False,
                    "confidence": 0.86,
                }
            )
        raise AssertionError(f"Unexpected schema {schema}")

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("how does keyword weighting work?")
    assert state["refused"] is False
    assert state["rewrite_count"] == 1
    assert len(state["rewritten_queries"]) == 1


@pytest.mark.asyncio
async def test_hard_retry_cap_triggers_calibrated_refusal(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        if schema == "RoutingDecision":
            return json.dumps({"route": "direct_rag", "reasoning": "ok", "sub_queries": []})
        if schema == "GradingDecision":
            return json.dumps(
                {
                    "relevant_chunk_ids": [],
                    "relevance_score": 0.1,
                    "is_sufficient": False,
                    "reasoning": "Missing from corpus.",
                }
            )
        if schema == "RewriteDecision":
            return json.dumps(
                {
                    "rewritten_query": f"refined query attempt {attempt + 1}",
                    "keywords": ["missing"],
                    "reasoning": "Try broader technical term.",
                }
            )
        raise AssertionError(f"Unexpected schema {schema}")

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("What is our AWS monthly bill in us-east-1?")
    assert state["refused"] is True
    assert state["rewrite_count"] == 2
    assert len(state["rewritten_queries"]) == 2
    assert "After 2 query rewrite attempt(s)" in state["refusal_reason"]


@pytest.mark.asyncio
async def test_strict_citation_gate_refuses_hallucinated_quote(populated_retriever, test_settings) -> None:
    def handler(schema, msgs, attempt):
        user_msg = msgs[-1].content
        if schema == "RoutingDecision":
            return json.dumps({"route": "direct_rag", "reasoning": "ok", "sub_queries": []})
        if schema == "GradingDecision":
            cid, _ = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "relevant_chunk_ids": [cid],
                    "relevance_score": 0.9,
                    "is_sufficient": True,
                    "reasoning": "Relevant.",
                }
            )
        if schema == "DraftAnswer":
            cid, _ = _extract_first_chunk(user_msg)
            return json.dumps(
                {
                    "answer": "Fabricated answer.",
                    "claims": [
                        {
                            "statement": "Hallucinated claim.",
                            "chunk_id": cid,
                            "exact_quote": "This completely fabricated quote does not exist anywhere in docs.",
                        }
                    ],
                    "insufficient_evidence": False,
                    "confidence": 0.9,
                }
            )
        raise AssertionError(f"Unexpected schema {schema}")

    runner = AgenticRAGRunner(
        AgentDependencies(
            retriever=populated_retriever,
            llm=ScriptedFakeLLM(handler),
            settings=test_settings,
        )
    )
    state = await runner.run("What is the embedding dim?")
    assert state["refused"] is True
    assert state["verification_report"].verified_claims == 0
    assert state["verification_report"].rejected_claims == 1
