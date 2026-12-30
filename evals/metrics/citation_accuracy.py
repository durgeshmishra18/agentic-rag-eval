"""Deterministic Citation Quote Accuracy evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def evaluate_citation_dataset(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute micro/macro citation accuracy across non-refused answers."""
    total_claims = 0
    verified_claims = 0
    exact_quote_claims = 0
    normalized_quote_claims = 0
    fuzzy_quote_claims = 0
    rejected_claims = 0
    hallucinated_chunk_ids = 0
    per_query_accuracies: list[float] = []
    answerable_answered = 0
    answerable_with_zero_claims = 0

    for row in records:
        expected_refuse = bool(row.get("expected_refuse", False))
        actual_refuse = bool(row.get("actual_refuse", False))
        if expected_refuse or actual_refuse:
            continue

        answerable_answered += 1
        claims = row.get("claims") or []
        if not claims:
            answerable_with_zero_claims += 1
            per_query_accuracies.append(0.0)
            continue

        q_verified = 0
        for claim in claims:
            total_claims += 1
            method = claim.get("verification_method", "rejected")
            if claim.get("verified", False):
                verified_claims += 1
                q_verified += 1
                if method == "exact_substring":
                    exact_quote_claims += 1
                elif method == "normalized_substring":
                    normalized_quote_claims += 1
                elif method == "fuzzy_match":
                    fuzzy_quote_claims += 1
            else:
                rejected_claims += 1
                if "not in the retrieved context" in str(claim.get("reason", "")):
                    hallucinated_chunk_ids += 1

        per_query_accuracies.append(q_verified / len(claims))

    micro_acc = round(verified_claims / total_claims, 4) if total_claims else 0.0
    macro_acc = (
        round(sum(per_query_accuracies) / len(per_query_accuracies), 4)
        if per_query_accuracies
        else 0.0
    )
    exact_rate = round(exact_quote_claims / total_claims, 4) if total_claims else 0.0

    return {
        "answered_queries": answerable_answered,
        "zero_claim_answers": answerable_with_zero_claims,
        "total_claims": total_claims,
        "verified_claims": verified_claims,
        "rejected_claims": rejected_claims,
        "exact_substring_claims": exact_quote_claims,
        "normalized_substring_claims": normalized_quote_claims,
        "fuzzy_match_claims": fuzzy_quote_claims,
        "hallucinated_chunk_ids": hallucinated_chunk_ids,
        "micro_accuracy": micro_acc,
        "macro_accuracy": macro_acc,
        "exact_quote_rate": exact_rate,
    }
