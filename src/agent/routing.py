"""Query routing and multi-hop question decomposition."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.agent.state import RouteType
from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse

ROUTING_SYSTEM_PROMPT = """You are the query router for a technical documentation RAG service.
Classify the user's question into exactly one route:
1. "direct_rag": Single focused technical question answerable from retrieved documentation chunks.
2. "multi_hop": Complex question requiring comparing, combining, or synthesizing facts across multiple distinct topics, components, or steps. When choosing "multi_hop", decompose into 2 to {max_sub_queries} focused, self-contained sub-queries.
3. "out_of_scope": Clearly unrelated to technical documentation (e.g., personal advice, weather, sports scores, jokes, live stock prices, creative fiction, or requests about secrets/credentials).

Rules:
- Be conservative with "out_of_scope": if the question could plausibly be answered by engineering or system documentation, choose "direct_rag" or "multi_hop".
- Keep sub-queries concise and retrieval-friendly."""


class RoutingDecision(BaseModel):
    """Structured query routing output."""

    route: RouteType = Field(..., description="direct_rag, multi_hop, or out_of_scope")
    reasoning: str = Field(..., description="Brief justification for the route.")
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Focused sub-queries when route == multi_hop.",
    )
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


async def route_query(
    query: str,
    llm: BaseLLMClient,
    *,
    max_sub_queries: int = 3,
    enable_multi_hop: bool = True,
) -> LLMResponse[RoutingDecision]:
    """Route an incoming query and optionally decompose multi-hop questions."""
    system_prompt = ROUTING_SYSTEM_PROMPT.format(max_sub_queries=max_sub_queries)
    if not enable_multi_hop:
        system_prompt += "\nMulti-hop decomposition is disabled; never return 'multi_hop'."

    response = await llm.generate_structured(
        messages=[
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=f"User query: {query}"),
        ],
        schema=RoutingDecision,
        temperature=0.0,
    )
    decision = response.parsed
    assert decision is not None

    if not enable_multi_hop and decision.route == "multi_hop":
        decision.route = "direct_rag"
        decision.sub_queries = []

    if decision.route == "multi_hop":
        cleaned = [sq.strip() for sq in decision.sub_queries if sq.strip()]
        if len(cleaned) < 2:
            decision.route = "direct_rag"
            decision.sub_queries = []
        else:
            decision.sub_queries = cleaned[:max_sub_queries]
    else:
        decision.sub_queries = []

    response.parsed = decision
    return response
