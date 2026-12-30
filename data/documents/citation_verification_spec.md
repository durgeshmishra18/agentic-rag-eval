---
title: Deterministic Citation Verification Specification
category: verification
version: 1.0
---

# Deterministic Citation Verification Specification

## Design Goal

Every factual claim emitted by the Evaluated Agentic RAG Service must be verifiable without calling another LLM. The `verify` node performs deterministic, reproducible claim-level verification mapping each claim to an actually retrieved `chunk_id` and a verified `exact_quote`.

## Structured Generation Contract

The `generate` node requires the LLM to return a `DraftAnswer` JSON object containing:

- `answer`: Concise technical synthesis grounded strictly in the retrieved context.
- `claims`: List of atomic `DraftClaim` objects, each with `statement`, `chunk_id`, and `exact_quote`.
- `insufficient_evidence`: Boolean flag set when the context lacks necessary facts.
- `confidence`: Float score between `0.0` and `1.0`.

## Three-Tier Deterministic Verification

Each `DraftClaim` is checked against the exact `chunk_lookup` map constructed from the query's `retrieved_chunks`:

1. **Pre-checks**: If `chunk_id` is absent from `retrieved_chunks`, the claim is immediately rejected. Quotes shorter than `8` non-whitespace characters are also rejected as trivial.
2. **Tier 1 (`exact_substring`)**: Checks whether `quote in chunk.text`. If true, verified with `match_score=1.0`.
3. **Tier 2 (`normalized_substring`)**: Normalizes curly quotes, em/en dashes, non-breaking spaces, soft hyphens, backticks, and collapsed whitespace on both strings (lowercased). If true, verified with `match_score=0.98`.
4. **Tier 3 (`fuzzy_match`)**: Runs sliding-window `SequenceMatcher` similarity at window ratios `0.9`, `1.0`, and `1.1`. Verified only if similarity is `>= CITATION_MIN_QUOTE_SIMILARITY` (default `0.85`).
5. **Rejection (`rejected`)**: All other claims fail verification and record the exact rejection reason and best similarity score.

## Strict Grounding Gate

The `VerificationReport` computes `accuracy = verified_claims / total_claims`. When `ENABLE_STRICT_CITATION_VERIFICATION=true`:

- If `verified_claims == 0`, the answer is blocked and routed to `refuse`.
- If `accuracy < MIN_GROUNDED_COVERAGE` (default `0.60`), the answer is blocked and routed to `refuse`.

## Audit Fields

Each returned `CitationClaim` exposes `claim_text`, `chunk_id`, `exact_quote`, `verified`, `verification_method`, `match_score`, `source`, `section`, `page_number`, and `reason`. Downstream compliance reviewers can audit every factual assertion directly against the indexed source text.
