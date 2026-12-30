---
title: LangGraph Agentic RAG Workflow
category: orchestration
version: 1.2
---

# LangGraph Agentic RAG Workflow

## Explicit StateGraph Design

The orchestration layer implements an explicit LangGraph `StateGraph` parameterized by the typed `AgentState` TypedDict. Rather than delegating control flow to an opaque black-box agent loop, every transition is defined via deterministic conditional edges and capped retry counters.

The seven graph nodes are: `route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, and `refuse`.

## Query Routing and Multi-Hop Decomposition

The `route` node classifies each incoming question into one of three routes:

- `direct_rag`: A single focused technical question answerable from retrieved documentation chunks.
- `multi_hop`: A complex question requiring synthesis across multiple distinct components or concepts. The router emits between `2` and `MAX_SUB_QUERIES` (default `3`) self-contained sub-queries.
- `out_of_scope`: Queries clearly unrelated to technical documentation (such as weather forecasts, sports scores, jokes, or secret credential requests). Out-of-scope queries bypass retrieval entirely and transition straight to `refuse`.

When `ENABLE_MULTI_HOP=false`, any `multi_hop` prediction is downgraded to `direct_rag` with an empty `sub_queries` list.

## Parallel Multi-Hop Retrieval

On the initial retrieval pass of a `multi_hop` query, the `retrieve` node executes all sub-queries concurrently using `asyncio.gather`. Results are deduplicated by `chunk_id`, keeping the highest `effective_score` (`rerank_score` if present, otherwise `retrieval_score`). Up to `2 * top_k` merged chunks are forwarded to the grader so cross-document facts are preserved.

## Relevance Grading and Corrective RAG (CRAG)

The `grade` node evaluates whether retrieved chunks provide sufficient evidence to answer the original user question without guessing. A chunk set is deemed sufficient only when all three conditions hold:

1. The grader sets `is_sufficient=true`.
2. `relevance_score >= RELEVANCE_THRESHOLD` (default `0.45`).
3. At least one valid `chunk_id` from the retrieved set is marked relevant.

If grading fails and `rewrite_count < max_retries` (hard default `MAX_REWRITE_RETRIES=2`), the conditional edge routes to `rewrite`. The rewriter expands acronyms, replaces vague terms with concrete technical identifiers, and avoids repeating prior queries. After incrementing `rewrite_count`, execution loops back to `retrieve`.

## Hard Retry Cap and Calibrated Refusal

The `rewrite_count` counter enforces a strict upper bound of `max_retries=2` (at most 3 total retrieval passes). If the final attempt still fails relevance grading, the graph routes deterministically to `refuse` instead of hallucinating or looping indefinitely.

The `refuse` node sets `refused=true`, `confidence=0.0`, and provides an explicit `refusal_reason` explaining whether the query was out of scope, lacked sufficient evidence after rewrites, or failed citation verification.
