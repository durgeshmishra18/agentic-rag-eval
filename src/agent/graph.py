"""Explicit LangGraph StateGraph orchestrating the self-correcting Agentic RAG pipeline."""

from __future__ import annotations

import time
from typing import Literal

from langgraph.graph import END, StateGraph

from src.agent.nodes import (
    AgentDependencies,
    make_generate_node,
    make_grade_node,
    make_refuse_node,
    make_retrieve_node,
    make_rewrite_node,
    make_route_node,
    make_verify_node,
)
from src.agent.state import AgentState
from src.observability.cost_tracker import QueryCostAccumulator
from src.observability.metrics import get_service_metrics
from src.observability.tracing import traced_span
from src.retrieval.models import RetrievalFilter, RetrievalMode


def _route_after_router(state: AgentState) -> Literal["retrieve", "refuse"]:
    if state.get("route") == "out_of_scope":
        return "refuse"
    return "retrieve"


def _route_after_grade(state: AgentState) -> Literal["generate", "rewrite", "refuse"]:
    if state.get("is_relevant", False):
        return "generate"
    rewrite_count = state.get("rewrite_count", 0)
    max_retries = state.get("max_retries", 2)
    if rewrite_count < max_retries:
        return "rewrite"
    return "refuse"


def _route_after_verify(state: AgentState) -> Literal["refuse", "__end__"]:
    if state.get("refused", False):
        return "refuse"
    return END


def build_agent_graph(deps: AgentDependencies):
    """Build and compile the explicit LangGraph StateGraph."""
    graph = StateGraph(AgentState)

    graph.add_node("route", make_route_node(deps))
    graph.add_node("retrieve", make_retrieve_node(deps))
    graph.add_node("grade", make_grade_node(deps))
    graph.add_node("rewrite", make_rewrite_node(deps))
    graph.add_node("generate", make_generate_node(deps))
    graph.add_node("verify", make_verify_node(deps))
    graph.add_node("refuse", make_refuse_node(deps))

    graph.set_entry_point("route")

    graph.add_conditional_edges(
        "route",
        _route_after_router,
        {"retrieve": "retrieve", "refuse": "refuse"},
    )
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        _route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        _route_after_verify,
        {"refuse": "refuse", END: END},
    )
    graph.add_edge("refuse", END)

    return graph.compile()


class AgenticRAGRunner:
    """High-level async runner wrapping the compiled LangGraph workflow."""

    def __init__(self, deps: AgentDependencies) -> None:
        self.deps = deps
        self.graph = build_agent_graph(deps)

    async def run(
        self,
        query: str,
        *,
        retrieval_filter: RetrievalFilter | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
    ) -> AgentState:
        """Execute a query through the full self-correcting Agentic RAG graph."""
        start = time.perf_counter()
        acc = QueryCostAccumulator()
        initial_state: AgentState = {
            "query": query,
            "active_query": query,
            "retrieval_filter": retrieval_filter,
            "retrieval_mode": retrieval_mode,
            "use_reranker": use_reranker,
            "top_k": top_k,
            "rewrite_count": 0,
            "max_retries": (
                self.deps.settings.max_rewrite_retries
                if max_retries is None
                else max_retries
            ),
            "rewritten_queries": [],
            "retrieval_latency_ms": 0.0,
            "cost_accumulator": acc,
            "trace_steps": [],
        }

        with traced_span(
            "agentic_rag.query",
            attributes={"rag.retrieval_mode": retrieval_mode, "rag.query": query[:120]},
        ) as span:
            final_state: AgentState = await self.graph.ainvoke(initial_state)
            total_ms = round((time.perf_counter() - start) * 1000.0, 2)
            final_state["total_latency_ms"] = total_ms

            report = final_state.get("verification_report")
            cost_acc = final_state.get("cost_accumulator") or acc
            refused = bool(final_state.get("refused", False))

            span.set_attribute("rag.refused", refused)
            span.set_attribute("rag.rewrite_count", final_state.get("rewrite_count", 0))
            span.set_attribute("rag.total_latency_ms", total_ms)
            span.set_attribute("rag.total_tokens", cost_acc.total_tokens)
            span.set_attribute("rag.estimated_cost_usd", cost_acc.estimated_cost_usd)

            get_service_metrics().record_query(
                latency_ms=total_ms,
                retrieval_latency_ms=final_state.get("retrieval_latency_ms", 0.0),
                refused=refused,
                rewrite_count=final_state.get("rewrite_count", 0),
                is_multi_hop=bool(final_state.get("is_multi_hop", False)),
                verified_claims=report.verified_claims if report else 0,
                rejected_claims=report.rejected_claims if report else 0,
                prompt_tokens=cost_acc.prompt_tokens,
                completion_tokens=cost_acc.completion_tokens,
                cost_usd=cost_acc.estimated_cost_usd,
            )
            return final_state

    async def run_stream(
        self,
        query: str,
        *,
        retrieval_filter: RetrievalFilter | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
    ):
        """Yield real-time node execution events and the final merged AgentState."""
        start = time.perf_counter()
        acc = QueryCostAccumulator()
        state: AgentState = {
            "query": query,
            "active_query": query,
            "retrieval_filter": retrieval_filter,
            "retrieval_mode": retrieval_mode,
            "use_reranker": use_reranker,
            "top_k": top_k,
            "rewrite_count": 0,
            "max_retries": (
                self.deps.settings.max_rewrite_retries
                if max_retries is None
                else max_retries
            ),
            "rewritten_queries": [],
            "retrieval_latency_ms": 0.0,
            "cost_accumulator": acc,
            "trace_steps": [],
        }

        with traced_span(
            "agentic_rag.query_stream",
            attributes={"rag.retrieval_mode": retrieval_mode, "rag.query": query[:120]},
        ) as span:
            async for update in self.graph.astream(state, stream_mode="updates"):
                for node_name, node_patch in update.items():
                    if not isinstance(node_patch, dict):
                        continue
                    state = {**state, **node_patch}
                    steps = node_patch.get("trace_steps") or []
                    latest_step = steps[-1].model_dump() if steps else None
                    yield {
                        "event": "node_complete",
                        "node": node_name,
                        "step": latest_step,
                    }

            total_ms = round((time.perf_counter() - start) * 1000.0, 2)
            state["total_latency_ms"] = total_ms

            report = state.get("verification_report")
            cost_acc = state.get("cost_accumulator") or acc
            refused = bool(state.get("refused", False))

            span.set_attribute("rag.refused", refused)
            span.set_attribute("rag.rewrite_count", state.get("rewrite_count", 0))
            span.set_attribute("rag.total_latency_ms", total_ms)
            span.set_attribute("rag.total_tokens", cost_acc.total_tokens)
            span.set_attribute("rag.estimated_cost_usd", cost_acc.estimated_cost_usd)

            get_service_metrics().record_query(
                latency_ms=total_ms,
                retrieval_latency_ms=state.get("retrieval_latency_ms", 0.0),
                refused=refused,
                rewrite_count=state.get("rewrite_count", 0),
                is_multi_hop=bool(state.get("is_multi_hop", False)),
                verified_claims=report.verified_claims if report else 0,
                rejected_claims=report.rejected_claims if report else 0,
                prompt_tokens=cost_acc.prompt_tokens,
                completion_tokens=cost_acc.completion_tokens,
                cost_usd=cost_acc.estimated_cost_usd,
            )
            yield {"event": "final", "state": state}
