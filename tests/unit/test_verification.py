"""Unit tests for deterministic claim-level citation verification."""

from __future__ import annotations

from src.agent.state import DraftClaim
from src.agent.verification import verify_claims, verify_single_claim
from src.retrieval.models import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="doc_abc_c0000_123456",
        doc_id="doc_abc",
        source="qdrant_hybrid_search.md",
        section="Named Vector Configuration",
        page_number=1,
        text=(
            "The dense vector uses `BAAI/bge-small-en-v1.5` producing 384-dimensional "
            "vectors compared with Cosine distance. Sparse vectors use Qdrant/bm25 with "
            "models.Modifier.IDF enabled."
        ),
        retrieval_score=0.9,
        rank=1,
    )


def test_exact_substring_verification() -> None:
    chunk = _sample_chunk()
    claim = DraftClaim(
        statement="Dense vectors are 384-dimensional using Cosine distance.",
        chunk_id=chunk.chunk_id,
        exact_quote="producing 384-dimensional vectors compared with Cosine distance.",
    )
    res = verify_single_claim(claim, {chunk.chunk_id: chunk})
    assert res.verified is True
    assert res.verification_method == "exact_substring"
    assert res.match_score == 1.0
    assert res.source == "qdrant_hybrid_search.md"


def test_normalized_substring_verification() -> None:
    chunk = _sample_chunk()
    claim = DraftClaim(
        statement="The service uses bge-small-en-v1.5 for dense vectors.",
        chunk_id=chunk.chunk_id,
        exact_quote="The dense vector uses  BAAI/bge-small-en-v1.5\nproducing 384-dimensional",
    )
    res = verify_single_claim(claim, {chunk.chunk_id: chunk})
    assert res.verified is True
    assert res.verification_method == "normalized_substring"
    assert res.match_score == 0.98


def test_fuzzy_match_verification_and_rejection() -> None:
    chunk = _sample_chunk()
    near = DraftClaim(
        statement="Sparse vectors use BM25 with IDF.",
        chunk_id=chunk.chunk_id,
        exact_quote="Sparse vectors use Qdrant/bm25 with models.Modifier.IDF enabld.",
    )
    res_near = verify_single_claim(near, {chunk.chunk_id: chunk}, min_quote_similarity=0.85)
    assert res_near.verified is True
    assert res_near.verification_method == "fuzzy_match"
    assert res_near.match_score >= 0.85

    fabricated = DraftClaim(
        statement="Vectors use 1536 dimensions with Euclidean distance.",
        chunk_id=chunk.chunk_id,
        exact_quote="The system stores 1536-dim OpenAI embeddings with L2 norm.",
    )
    res_bad = verify_single_claim(fabricated, {chunk.chunk_id: chunk}, min_quote_similarity=0.85)
    assert res_bad.verified is False
    assert res_bad.verification_method == "rejected"


def test_rejects_hallucinated_chunk_id_and_short_quote() -> None:
    chunk = _sample_chunk()
    bad_id = DraftClaim(
        statement="Some claim.",
        chunk_id="nonexistent_chunk_999",
        exact_quote="producing 384-dimensional vectors",
    )
    short_q = DraftClaim(
        statement="Tiny quote.",
        chunk_id=chunk.chunk_id,
        exact_quote="IDF",
    )
    report = verify_claims([bad_id, short_q], [chunk])
    assert report.total_claims == 2
    assert report.verified_claims == 0
    assert report.rejected_claims == 2
    assert report.accuracy == 0.0
    assert report.all_verified is False
    assert "not in the retrieved context" in report.claims[0].reason
    assert "too short" in report.claims[1].reason
