"""Deterministic claim-level citation verification against retrieved chunk text."""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from src.agent.state import CitationClaim, DraftClaim, VerificationReport
from src.retrieval.models import RetrievedChunk

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u00ad": "",
    }
)


def normalize_text(text: str) -> str:
    """Normalize typography and collapse whitespace for deterministic quote comparison."""
    cleaned = text.translate(_PUNCT_MAP).replace("`", "")
    return _WHITESPACE_RE.sub(" ", cleaned).strip().lower()


def _best_window_similarity(needle: str, haystack: str) -> float:
    """Compute highest SequenceMatcher ratio between needle and sliding windows of haystack."""
    n_len = len(needle)
    h_len = len(haystack)
    if n_len == 0 or h_len == 0:
        return 0.0
    if needle in haystack:
        return 1.0
    if h_len <= n_len:
        return SequenceMatcher(None, needle, haystack).ratio()

    # Step size balances accuracy and O(N) runtime on normal chunk sizes
    step = max(1, n_len // 10)
    best = 0.0
    window_sizes = {n_len, max(1, int(n_len * 0.9)), min(h_len, int(n_len * 1.1))}
    for w_size in window_sizes:
        if w_size > h_len:
            continue
        for start in range(0, h_len - w_size + 1, step):
            ratio = SequenceMatcher(None, needle, haystack[start : start + w_size]).ratio()
            if ratio > best:
                best = ratio
                if best >= 0.98:
                    return best
    return best


def verify_single_claim(
    claim: DraftClaim,
    chunk_lookup: dict[str, RetrievedChunk],
    *,
    min_quote_similarity: float = 0.85,
    min_quote_chars: int = 8,
) -> CitationClaim:
    """Deterministically verify one claim's chunk_id and exact_quote."""
    chunk = chunk_lookup.get(claim.chunk_id)
    if chunk is None:
        return CitationClaim(
            claim_text=claim.statement,
            chunk_id=claim.chunk_id,
            exact_quote=claim.exact_quote,
            verified=False,
            verification_method="rejected",
            match_score=0.0,
            reason=f"chunk_id {claim.chunk_id!r} was not in the retrieved context.",
        )

    quote = claim.exact_quote.strip()
    if len(quote) < min_quote_chars:
        return CitationClaim(
            claim_text=claim.statement,
            chunk_id=claim.chunk_id,
            exact_quote=claim.exact_quote,
            verified=False,
            verification_method="rejected",
            match_score=0.0,
            source=chunk.source,
            section=chunk.section,
            page_number=chunk.page_number,
            reason=f"exact_quote too short ({len(quote)} chars < {min_quote_chars}).",
        )

    # Tier 1: exact raw substring match
    if quote in chunk.text:
        return CitationClaim(
            claim_text=claim.statement,
            chunk_id=claim.chunk_id,
            exact_quote=quote,
            verified=True,
            verification_method="exact_substring",
            match_score=1.0,
            source=chunk.source,
            section=chunk.section,
            page_number=chunk.page_number,
            reason="Exact character-for-character substring verified.",
        )

    # Tier 2: normalized whitespace / punctuation substring match
    norm_quote = normalize_text(quote)
    norm_chunk = normalize_text(chunk.text)
    if norm_quote and norm_quote in norm_chunk:
        return CitationClaim(
            claim_text=claim.statement,
            chunk_id=claim.chunk_id,
            exact_quote=quote,
            verified=True,
            verification_method="normalized_substring",
            match_score=0.98,
            source=chunk.source,
            section=chunk.section,
            page_number=chunk.page_number,
            reason="Quote verified after whitespace/typography normalization.",
        )

    # Tier 3: bounded fuzzy window similarity
    similarity = round(_best_window_similarity(norm_quote, norm_chunk), 4)
    if similarity >= min_quote_similarity:
        return CitationClaim(
            claim_text=claim.statement,
            chunk_id=claim.chunk_id,
            exact_quote=quote,
            verified=True,
            verification_method="fuzzy_match",
            match_score=similarity,
            source=chunk.source,
            section=chunk.section,
            page_number=chunk.page_number,
            reason=f"Quote matched with fuzzy similarity {similarity:.2f} >= {min_quote_similarity:.2f}.",
        )

    return CitationClaim(
        claim_text=claim.statement,
        chunk_id=claim.chunk_id,
        exact_quote=quote,
        verified=False,
        verification_method="rejected",
        match_score=similarity,
        source=chunk.source,
        section=chunk.section,
        page_number=chunk.page_number,
        reason=(
            f"Quote not found in chunk {claim.chunk_id!r} "
            f"(best similarity {similarity:.2f} < {min_quote_similarity:.2f})."
        ),
    )


def verify_claims(
    claims: Sequence[DraftClaim],
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    min_quote_similarity: float = 0.85,
    min_quote_chars: int = 8,
) -> VerificationReport:
    """Verify all generated claims deterministically against retrieved chunk text."""
    chunk_lookup = {c.chunk_id: c for c in retrieved_chunks}
    verified_results = [
        verify_single_claim(
            claim,
            chunk_lookup,
            min_quote_similarity=min_quote_similarity,
            min_quote_chars=min_quote_chars,
        )
        for claim in claims
    ]
    total = len(verified_results)
    passed = sum(1 for c in verified_results if c.verified)
    rejected = total - passed
    accuracy = round(passed / total, 4) if total > 0 else 0.0

    return VerificationReport(
        total_claims=total,
        verified_claims=passed,
        rejected_claims=rejected,
        accuracy=accuracy,
        all_verified=(total > 0 and rejected == 0),
        claims=verified_results,
    )
