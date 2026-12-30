"""LangGraph node implementations with OpenTelemetry spans and cost tracking."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from src.agent.generation import generate_grounded_answer
from src.agent.grading import grade_retrieved_chunks
from src.agent.rewriting import rewrite_query
from src.agent.routing import route_query
from src.agent.state import AgentState, TraceStep, VerificationReport
from src.agent.verification import verify_claims
from src.config import Settings
from src.llm.base import BaseLLMClient, LLMResponse
from src.observability.cost_tracker import QueryCostAccumulator
from src.observability.tracing import traced_span
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedChunk


@dataclass(slots=True)
class AgentDependencies:
    """Injected runtime dependencies shared across all LangGraph nodes."""

    retriever: HybridRetriever
    llm: BaseLLMClient
    settings: Settings


def _get_cost_acc(state: AgentState) -> QueryCostAccumulator:
    acc = state.get("cost_accumulator")
    if acc is None:
        acc = QueryCostAccumulator()
    return acc


def _record_llm_cost(acc: QueryCostAccumulator, step: str, resp: LLMResponse) -> None:
    acc.record(
        step=step,
        model=resp.model,
        provider=resp.provider,
        prompt_tokens=resp.usage.prompt_tokens,
        completion_tokens=resp.usage.completion_tokens,
        latency_ms=resp.latency_ms,
        estimated_cost_usd=resp.usage.estimated_cost_usd,
    )


def _append_trace(state: AgentState, step: TraceStep) -> list[TraceStep]:
    return [*state.get("trace_steps", []), step]


def _dedupe_chunks(chunks: list[RetrievedChunk], max_chunks: int) -> list[RetrievedChunk]:
    """Deduplicate chunks across multi-hop sub-queries keeping the highest score."""
    best_by_id: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        existing = best_by_id.get(chunk.chunk_id)
        if existing is None or chunk.effective_score > existing.effective_score:
            best_by_id[chunk.chunk_id] = chunk
    ordered = sorted(best_by_id.values(), key=lambda c: c.effective_score, reverse=True)
    return [c.model_copy(update={"rank": i}) for i, c in enumerate(ordered[:max_chunks], start=1)]


def make_route_node(deps: AgentDependencies):
    async def route_node(state: AgentState) -> dict:
        start = time.perf_counter()
        acc = _get_cost_acc(state)
        query = state["query"]
        with traced_span("agent.route", attributes={"agent.query_len": len(query)}) as span:
            resp = await route_query(
                query,
                deps.llm,
                max_sub_queries=deps.settings.max_sub_queries,
                enable_multi_hop=deps.settings.enable_multi_hop,
            )
            _record_llm_cost(acc, "route", resp)
            decision = resp.parsed
            assert decision is not None
            span.set_attribute("agent.route", decision.route)
            span.set_attribute("agent.sub_query_count", len(decision.sub_queries))

            latency_ms = (time.perf_counter() - start) * 1000.0
            return {
                "active_query": query,
                "route": decision.route,
                "route_reasoning": decision.reasoning,
                "is_multi_hop": decision.route == "multi_hop",
                "sub_queries": decision.sub_queries,
                "rewrite_count": state.get("rewrite_count", 0),
                "max_retries": state.get("max_retries", deps.settings.max_rewrite_retries),
                "rewritten_queries": state.get("rewritten_queries", []),
                "cost_accumulator": acc,
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="route",
                        summary=f"Routed to '{decision.route}' ({len(decision.sub_queries)} sub-queries)",
                        latency_ms=round(latency_ms, 2),
                        metadata={"reasoning": decision.reasoning},
                    ),
                ),
            }

    return route_node


def make_retrieve_node(deps: AgentDependencies):
    async def retrieve_node(state: AgentState) -> dict:
        start = time.perf_counter()
        mode = state.get("retrieval_mode", "hybrid")
        use_reranker = state.get("use_reranker")
        top_k = state.get("top_k") or deps.settings.reranker_top_k
        retrieval_filter = state.get("retrieval_filter")

        # On first pass of multi-hop queries, retrieve in parallel per sub-query.
        # On CRAG rewrite passes, retrieve using the rewritten active_query.
        is_first_pass = state.get("rewrite_count", 0) == 0
        sub_queries = state.get("sub_queries") or []
        queries = (
            sub_queries
            if (is_first_pass and state.get("is_multi_hop") and sub_queries)
            else [state.get("active_query") or state["query"]]
        )

        with traced_span(
            "agent.retrieve",
            attributes={
                "agent.retrieval_queries": len(queries),
                "agent.rewrite_count": state.get("rewrite_count", 0),
            },
        ) as span:
            results = await asyncio.gather(
                *[
                    deps.retriever.retrieve(
                        q,
                        mode=mode,
                        top_k=top_k,
                        use_reranker=use_reranker,
                        retrieval_filter=retrieval_filter,
                    )
                    for q in queries
                ]
            )
            all_chunks: list[RetrievedChunk] = []
            candidates = 0
            for res in results:
                all_chunks.extend(res.chunks)
                candidates += res.candidates_considered

            max_keep = max(top_k, top_k * 2 if len(queries) > 1 else top_k)
            deduped = _dedupe_chunks(all_chunks, max_chunks=max_keep)
            latency_ms = (time.perf_counter() - start) * 1000.0
            total_ret_ms = state.get("retrieval_latency_ms", 0.0) + latency_ms

            span.set_attribute("agent.retrieved_count", len(deduped))
            return {
                "retrieved_chunks": deduped,
                "candidates_considered": candidates,
                "retrieval_latency_ms": round(total_ret_ms, 2),
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="retrieve",
                        summary=f"Retrieved {len(deduped)} chunks across {len(queries)} query/queries ({mode})",
                        latency_ms=round(latency_ms, 2),
                        metadata={"queries": queries, "candidates": candidates},
                    ),
                ),
            }

    return retrieve_node


def make_grade_node(deps: AgentDependencies):
    async def grade_node(state: AgentState) -> dict:
        start = time.perf_counter()
        acc = _get_cost_acc(state)
        chunks = state.get("retrieved_chunks", [])
        query = state["query"]

        with traced_span("agent.grade", attributes={"agent.chunks_in": len(chunks)}) as span:
            resp = await grade_retrieved_chunks(
                query,
                chunks,
                deps.llm,
                relevance_threshold=deps.settings.relevance_threshold,
            )
            if resp.provider != "system":
                _record_llm_cost(acc, "grade", resp)
            decision = resp.parsed
            assert decision is not None

            span.set_attribute("agent.relevance_score", decision.relevance_score)
            span.set_attribute("agent.is_relevant", decision.is_sufficient)
            latency_ms = (time.perf_counter() - start) * 1000.0

            return {
                "relevance_score": decision.relevance_score,
                "is_relevant": decision.is_sufficient,
                "relevant_chunk_ids": decision.relevant_chunk_ids,
                "grading_reasoning": decision.reasoning,
                "cost_accumulator": acc,
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="grade",
                        summary=(
                            f"Graded score={decision.relevance_score:.2f}, "
                            f"sufficient={decision.is_sufficient} "
                            f"({len(decision.relevant_chunk_ids)} relevant)"
                        ),
                        latency_ms=round(latency_ms, 2),
                        metadata={"reasoning": decision.reasoning},
                    ),
                ),
            }

    return grade_node


def make_rewrite_node(deps: AgentDependencies):
    async def rewrite_node(state: AgentState) -> dict:
        start = time.perf_counter()
        acc = _get_cost_acc(state)
        next_count = state.get("rewrite_count", 0) + 1
        prev_rewrites = list(state.get("rewritten_queries", []))

        with traced_span("agent.rewrite", attributes={"agent.rewrite_attempt": next_count}) as span:
            resp = await rewrite_query(
                original_query=state["query"],
                current_query=state.get("active_query") or state["query"],
                feedback=state.get("grading_reasoning", "Insufficient relevance."),
                previous_chunks=state.get("retrieved_chunks", []),
                previous_rewrites=prev_rewrites,
                llm=deps.llm,
            )
            _record_llm_cost(acc, "rewrite", resp)
            decision = resp.parsed
            assert decision is not None

            rewritten = decision.rewritten_query.strip()
            prev_rewrites.append(rewritten)
            span.set_attribute("agent.rewritten_query", rewritten)
            latency_ms = (time.perf_counter() - start) * 1000.0

            return {
                "active_query": rewritten,
                "rewrite_count": next_count,
                "rewritten_queries": prev_rewrites,
                "cost_accumulator": acc,
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="rewrite",
                        summary=f"Rewrite #{next_count}: {rewritten}",
                        latency_ms=round(latency_ms, 2),
                        metadata={"reasoning": decision.reasoning},
                    ),
                ),
            }

    return rewrite_node


def make_generate_node(deps: AgentDependencies):
    async def generate_node(state: AgentState) -> dict:
        start = time.perf_counter()
        acc = _get_cost_acc(state)
        all_chunks = state.get("retrieved_chunks", [])
        relevant_ids = set(state.get("relevant_chunk_ids", []))
        context_chunks = [c for c in all_chunks if c.chunk_id in relevant_ids] or all_chunks

        with traced_span(
            "agent.generate",
            attributes={"agent.context_chunks": len(context_chunks)},
        ) as span:
            resp = await generate_grounded_answer(
                state["query"],
                context_chunks,
                deps.llm,
            )
            if resp.provider != "system":
                _record_llm_cost(acc, "generate", resp)
            draft = resp.parsed
            assert draft is not None
            span.set_attribute("agent.draft_claims", len(draft.claims))
            span.set_attribute("agent.insufficient_evidence", draft.insufficient_evidence)
            latency_ms = (time.perf_counter() - start) * 1000.0

            return {
                "draft_answer": draft.answer,
                "draft_claims": draft.claims,
                "insufficient_evidence": draft.insufficient_evidence,
                "confidence": draft.confidence,
                "cost_accumulator": acc,
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="generate",
                        summary=f"Generated draft with {len(draft.claims)} claims (insufficient={draft.insufficient_evidence})",
                        latency_ms=round(latency_ms, 2),
                    ),
                ),
            }

    return generate_node


def make_verify_node(deps: AgentDependencies):
    async def verify_node(state: AgentState) -> dict:
        start = time.perf_counter()
        draft_claims = state.get("draft_claims", [])
        chunks = state.get("retrieved_chunks", [])
        insufficient = state.get("insufficient_evidence", False)

        with traced_span("agent.verify", attributes={"agent.claims_in": len(draft_claims)}) as span:
            if insufficient or not draft_claims:
                report = VerificationReport(
                    total_claims=0,
                    verified_claims=0,
                    rejected_claims=0,
                    accuracy=0.0,
                    all_verified=False,
                    claims=[],
                )
                refused = True
                reason = (
                    "The indexed documentation does not contain sufficient evidence "
                    "to provide a verified answer."
                )
                final_answer = ""
            else:
                report = verify_claims(
                    draft_claims,
                    chunks,
                    min_quote_similarity=deps.settings.citation_min_quote_similarity,
                )
                strict = deps.settings.enable_strict_citation_verification
                if report.verified_claims == 0:
                    refused = True
                    reason = (
                        "All generated claims failed deterministic citation verification "
                        "against the retrieved source chunks."
                    )
                    final_answer = ""
                elif strict and report.accuracy < deps.settings.min_grounded_coverage:
                    refused = True
                    reason = (
                        f"Citation verification accuracy ({report.accuracy:.2f}) fell below "
                        f"required grounding threshold ({deps.settings.min_grounded_coverage:.2f})."
                    )
                    final_answer = ""
                else:
                    refused = False
                    reason = ""
                    final_answer = state.get("draft_answer", "")

            span.set_attribute("agent.verified_claims", report.verified_claims)
            span.set_attribute("agent.rejected_claims", report.rejected_claims)
            span.set_attribute("agent.citation_accuracy", report.accuracy)
            span.set_attribute("agent.refused", refused)
            latency_ms = (time.perf_counter() - start) * 1000.0

            return {
                "verification_report": report,
                "citations": report.claims,
                "final_answer": final_answer,
                "refused": refused,
                "refusal_reason": reason,
                "trace_steps": _append_trace(
                    state,
                    TraceStep(
                        node="verify",
                        summary=(
                            f"Verified {report.verified_claims}/{report.total_claims} claims "
                            f"(accuracy={report.accuracy:.2f}, refused={refused})"
                        ),
                        latency_ms=round(latency_ms, 2),
                    ),
                ),
            }

    return verify_node


def make_refuse_node(deps: AgentDependencies):
    async def refuse_node(state: AgentState) -> dict:
        route = state.get("route", "direct_rag")
        if state.get("refusal_reason"):
            reason = state["refusal_reason"]
        elif route == "out_of_scope":
            reason = (
                "This query is outside the scope of the indexed technical documentation."
            )
        else:
            rewrites = state.get("rewrite_count", 0)
            reason = (
                f"After {rewrites} query rewrite attempt(s), no sufficiently relevant "
                "documentation evidence was found to answer this question reliably."
            )

        message = f"I cannot answer this question based on the indexed documentation. {reason}"
        report = state.get("verification_report") or VerificationReport(
            total_claims=0,
            verified_claims=0,
            rejected_claims=0,
            accuracy=0.0,
            all_verified=False,
            claims=[],
        )
        return {
            "final_answer": message,
            "refused": True,
            "refusal_reason": reason,
            "confidence": 0.0,
            "verification_report": report,
            "citations": report.claims,
            "trace_steps": _append_trace(
                state,
                TraceStep(
                    node="refuse",
                    summary=f"Calibrated refusal: {reason}",
                    latency_ms=0.0,
                ),
            ),
        }

    return refuse_node
